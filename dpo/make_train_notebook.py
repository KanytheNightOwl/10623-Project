"""Build dpo/train_dpo.ipynb: DPO training on the preference pairs, then generation and scoring on the test split.

Run after editing a cell:  python dpo/make_train_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
MD, CODE = "markdown", "code"

CELLS = [
(MD, r"""# Strategy 3: DPO training (misconception targeting)

**10-423 course project: Comparing Personalization Strategies for LLM-Based Math Tutors**

**Strategy.** The tutor sees the student's profile (like profile prompting) and is trained with **DPO** to prefer
replies that target this student's mistake. The (chosen, rejected) pairs come from `build_dpo_pairs.ipynb`.

**What this notebook does**
1. Loads Qwen2.5-1.5B-Instruct with the baseline LoRA and **merges** it. The merged baseline is both the starting
   point and the frozen reference model.
2. Trains a **new LoRA** with TRL's `DPOTrainer` on `pairs_train_v2.jsonl` (lr 5e-5, effective batch 8, beta 0.3),
   with `pairs_eval_v2.jsonl` as the eval set. (v1 used `pairs_train.jsonl` and beta 0.1, and leaked the answer in 26%
   of test turns; its files are kept.) `ref_model=None`, so TRL gets the reference by switching the new
   adapter off.
3. Shows training curves and 10 eval replies before and after DPO.
4. Generates a reply for **all 3,004 test turns** (same turns, prompt and greedy decoding as the other strategies,
   with the profile line), scores them with the same metrics, and saves `dpo_v2_predictions.csv` for the judge.

**How to run.** Runtime > Change runtime type > GPU (A100). Run the install cell, then Runtime > Restart session,
then Runtime > Run all. The adapter and predictions are saved to Drive, so a re-run skips finished steps."""),

(CODE, r"""!pip -q install "transformers==5.22.1" "trl==1.17.1" "peft" "accelerate" "datasets" "sacrebleu" "bert_score" "pandas"
# Colab ships an old torchao that makes peft crash; we do not use it.
!pip -q uninstall -y torchao"""),

(MD, r"""## 0. Settings
Keep `model_name`, `max_history_turns` and `max_new_tokens` identical to the other strategies so every strategy is
scored on the same turns with the same prompt and reply length."""),

(CODE, r"""CONFIG = {
    "seed": 0,
    "local_test": False,            # True = tiny model and fake pairs, to check the notebook runs end to end
    "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "project_dir": "/content/drive/MyDrive/mathdial_project/",
    "adapter_dir": "qwen_baseline_lora",     # baseline LoRA, inside project_dir
    "pairs_dir": "dpo_pairs",                # output of build_dpo_pairs.ipynb, inside project_dir
    "pairs_tag": "_v2",                      # pairs_train_v2.jsonl / pairs_eval_v2.jsonl ("" = the v1 pairs)
    "dpo_adapter_dir": "qwen_dpo_lora_v2",   # where the new DPO LoRA is saved, inside project_dir (v1: qwen_dpo_lora)
    "out_name": "dpo_v2",                    # dpo_v2_predictions.csv, dpo_v2_results.csv, ... (v1: dpo)
    "label": "DPO v2 (misconception targeting)",   # row name in the results and for the judge
    "max_history_turns": 12,        # same as baseline
    "max_new_tokens": 160,          # reply length, same as baseline
    "gen_batch_size": 32,
    "include_profile": True,        # DPO sees the profile, exactly as in the pair notebook

    # DPO (Midway Plan: lr 5e-5, batch 8, beta 0.1; v2 raises beta to 0.3). DECISION: epochs.
    "beta": 0.3,                    # v2: 0.3 keeps the model closer to the baseline (v1 used 0.1 and drifted into
                                    # writing out the answer: 26% leakage vs 6%)
    "learning_rate": 5e-5,
    "per_device_batch": 4,
    "grad_accum": 2,                # 4 x 2 = effective batch 8
    "epochs": 2,
    "warmup": 0.1,                  # share of steps
    "max_length": 2048,             # prompt + reply tokens. Prompts are ~640 tokens on average, at most ~1,470;
                                    # a pair that doesn't fit is DROPPED by TRL, so keep this above the longest
    # New LoRA: same rank, alpha and target modules as the baseline adapter (read from its adapter_config.json)
    "lora_dropout": 0.05,
    "gradient_checkpointing": False, # turned on automatically below 60 GB, e.g. A100 40 GB, L4, T4
    "retrain": False,               # True = train again even if the DPO adapter is already saved
    "gpu_price_per_hour": None,
}

if CONFIG["local_test"]:
    CONFIG.update({"model_name": "Qwen/Qwen2.5-0.5B-Instruct", "project_dir": "dpo_train_local_test/",
                   "gen_batch_size": 4, "max_new_tokens": 24, "epochs": 1,
                   "per_device_batch": 2, "grad_accum": 1})
else:
    from google.colab import drive
    drive.mount("/content/drive")"""),

(MD, r"""## 1. Load MathDial, the pairs, and the helpers
`make_examples` and `build_messages` are copied unchanged from the baseline notebook, so the test turns line up
one-to-one with `baseline_predictions.csv` and the prompt is the one the baseline adapter was trained on."""),

(CODE, r"""import contextlib, gc, json, os, random, re, time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset

random.seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"]); torch.manual_seed(CONFIG["seed"])
P = CONFIG["project_dir"]
os.makedirs(P, exist_ok=True)

df_test = load_dataset("eth-nlped/mathdial")["test"].to_pandas()
TURN_RE = re.compile(r"^(?P<label>[^:\n()]{1,40}?)\s*:\s*(?:\((?P<act>[^)]*)\))?\s*(?P<text>.*)$", re.S)


def parse_conversation(conv):
    turns = []
    for chunk in conv.split("|EOM|"):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = TURN_RE.match(chunk)
        if m is None:
            turns.append({"speaker": "Unknown", "act": None, "text": chunk})
            continue
        speaker = "Teacher" if m["label"].strip().lower() == "teacher" else "Student"
        turns.append({"speaker": speaker, "act": m["act"], "text": m["text"].strip()})
    return turns


def make_examples(df):
    # One example per teacher turn that answers a student message (same as the baseline notebook).
    rows = []
    for conv_id, (_, r) in enumerate(df.iterrows()):   # qid is NOT unique (several dialogues share a problem)
        turns = parse_conversation(r["conversation"])
        for i, t in enumerate(turns):
            if t["speaker"] != "Teacher" or i == 0 or turns[i - 1]["speaker"] != "Student":
                continue
            rows.append({"qid": r["qid"], "conv_id": conv_id, "question": r["question"],
                         "ground_truth": r["ground_truth"],
                         "student_incorrect_solution": r["student_incorrect_solution"],
                         "student_profile": r["student_profile"], "history": turns[:i],
                         "turn_index": i, "target": t["text"], "target_act": t["act"]})
    for pos, row in enumerate(rows):
        row["pos"] = pos      # position in the full test list = row of baseline_predictions.csv
    return rows


SYSTEM_BASE = ("You are a patient math tutor for a 7th-grade student. Help the student find their own mistake "
               "with short questions and hints. Do not state the final answer.")


def build_messages(e, include_profile=False, extra_instruction=""):
    system = (SYSTEM_BASE
              + f"\n\nProblem: {e['question']}"
              + f"\nCorrect solution (for you only, do not reveal): {e['ground_truth']}"
              + f"\nStudent's incorrect attempt: {e['student_incorrect_solution']}")
    if include_profile:
        system += f"\nAbout this student: {e['student_profile']}"
    if extra_instruction:
        system += "\n\n" + extra_instruction
    msgs = [{"role": "system", "content": system}]
    for t in e["history"][-CONFIG["max_history_turns"]:]:
        msgs.append({"role": "assistant" if t["speaker"] == "Teacher" else "user", "content": t["text"]})
    if msgs[1]["role"] == "assistant":   # chat templates expect the user to speak first
        msgs.insert(1, {"role": "user", "content": "Hi, I need help with this problem."})
    return msgs


test_examples = make_examples(df_test)
print(f"{len(df_test)} test dialogues, {len(test_examples)} test turns")

if CONFIG["local_test"]:
    # Fake pairs from TEST turns (local check only): chosen = the human reply, rejected = a reply that leaks.
    fake = [{"prompt": build_messages(e, True), "chosen": [{"role": "assistant", "content": e["target"]}],
             "rejected": [{"role": "assistant", "content": f"The answer is {e['ground_truth'].split()[-1]}."}]}
            for e in test_examples[:24]]
    os.makedirs(P + CONFIG["pairs_dir"], exist_ok=True)
    for name, rows in [("train", fake[:16]), ("eval", fake[16:])]:
        with open(P + CONFIG["pairs_dir"] + f"/pairs_{name}{CONFIG['pairs_tag']}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    test_examples = test_examples[:8]


def read_pairs(name):
    with open(P + CONFIG["pairs_dir"] + f"/pairs_{name}{CONFIG['pairs_tag']}.jsonl") as f:
        return [json.loads(l) for l in f]


train_pairs, eval_pairs = read_pairs("train"), read_pairs("eval")
print(f"DPO pairs: {len(train_pairs)} train, {len(eval_pairs)} eval")
steps = len(train_pairs) * CONFIG["epochs"] // (CONFIG["per_device_batch"] * CONFIG["grad_accum"])
print(f"About {steps} optimizer steps ({CONFIG['epochs']} epochs, effective batch "
      f"{CONFIG['per_device_batch'] * CONFIG['grad_accum']})")
if len(train_pairs) < 200 and not CONFIG["local_test"]:
    print("NOTE: fewer than 200 training pairs. Treat this run as a pilot: it checks the pipeline, "
          "not whether DPO works.")
ex = train_pairs[0]
print("\nExample pair. Student:", ex["prompt"][-1]["content"][:200])
print("  chosen:  ", ex["chosen"][0]["content"][:200])
print("  rejected:", ex["rejected"][0]["content"][:200])"""),

(CODE, r"""GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU/MPS"
# bfloat16 only where the GPU has it natively (compute capability 8.0+: A100, L4, ...). On a T4, PyTorch reports bf16 as
# "supported" through slow emulation, and TRL's log-prob kernel then fails, so a T4 uses float32.
DTYPE = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
         else torch.float32)
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
if torch.cuda.is_available() and (DTYPE == torch.float32 or GPU_GB < 60) and not CONFIG["local_test"]:
    # Below 60 GB (a 40 GB A100 ran out of memory with batch 4; also a 24 GB L4, or a 16 GB T4 that has no bfloat16 and
    # so runs in float32; fp16 can overflow with Qwen2.5), a batch of 4 long pairs does not fit. Train on one pair at
    # a time with the same effective batch of 8, and recompute activations (gradient checkpointing). Same training,
    # just slower. An 80 GB A100 or H100 keeps batch 4.
    CONFIG.update({"grad_accum": CONFIG["per_device_batch"] * CONFIG["grad_accum"], "per_device_batch": 1,
                   "gradient_checkpointing": True, "gen_batch_size": 16})
    print(f"{GPU_NAME} ({GPU_GB:.0f} GB, {str(DTYPE)}): batch 1 x {CONFIG['grad_accum']} accumulation steps, "
          "gradient checkpointing on, generation batch 16")
compute_log = []


class timed:
    def __init__(self, step):
        self.step = step
    def __enter__(self):
        self.t0 = time.time()
    def __exit__(self, *exc):
        minutes = (time.time() - self.t0) / 60
        compute_log.append({"step": self.step, "gpu": GPU_NAME, "minutes": round(minutes, 1)})
        print(f"[compute] {self.step}: {minutes:.1f} min on {GPU_NAME}")


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()"""),

(MD, r"""## 2. Load the baseline and merge its LoRA
The merged baseline is the DPO starting point **and** the reference model: TRL computes reference log-probs by
switching the new DPO adapter off, which leaves exactly the merged baseline."""),

(CODE, r"""from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(CONFIG["model_name"])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

adapter_path = P + CONFIG["adapter_dir"]
if CONFIG["local_test"] and not os.path.exists(adapter_path + "/adapter_config.json"):
    # local check only: a random baseline adapter
    from peft import get_peft_model
    tmp = get_peft_model(AutoModelForCausalLM.from_pretrained(CONFIG["model_name"]),
                         LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    tmp.save_pretrained(adapter_path)
    del tmp
assert os.path.exists(adapter_path + "/adapter_config.json"), f"No baseline adapter at {adapter_path}"

base_cfg = json.load(open(adapter_path + "/adapter_config.json"))
lora_config = LoraConfig(r=base_cfg["r"], lora_alpha=base_cfg["lora_alpha"],
                         target_modules=base_cfg["target_modules"], lora_dropout=CONFIG["lora_dropout"],
                         bias="none", task_type="CAUSAL_LM")
print(f"New DPO LoRA: r={lora_config.r}, alpha={lora_config.lora_alpha}, targets={sorted(lora_config.target_modules)}")


def load_merged_baseline():
    m = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=DTYPE, device_map="auto")
    return PeftModel.from_pretrained(m, adapter_path).merge_and_unload()"""),

(MD, r"""## 3. Train DPO
Watch these numbers in the log (they are on the eval pairs when the row says `eval_`):
- `rewards/accuracies`: how often the model now prefers the chosen reply over the rejected one. Should rise above 0.5.
  At step 0 it is 0, because the model still equals the reference, so both rewards are exactly 0 (a tie).
- `rewards/margins`: chosen reward minus rejected reward. Should grow.
- `logps/chosen`: log-probability of the chosen replies. If it falls a lot, the model is pushing both replies down
  and may start writing odd text; read the generations below before trusting the scores."""),

(CODE, r"""from trl import DPOConfig, DPOTrainer

dpo_path = P + CONFIG["dpo_adapter_dir"]
log_path = P + f"{CONFIG['out_name']}_train_log.csv"
already = os.path.exists(dpo_path + "/adapter_config.json") and not CONFIG["retrain"]

if already:
    print("DPO adapter already saved at", dpo_path, "- loading it (set retrain=True to train again).")
    model = PeftModel.from_pretrained(load_merged_baseline(), dpo_path)
else:
    args = DPOConfig(
        output_dir="/content/dpo_checkpoints" if not CONFIG["local_test"] else "dpo_checkpoints_local",
        beta=CONFIG["beta"], learning_rate=CONFIG["learning_rate"],
        per_device_train_batch_size=CONFIG["per_device_batch"], per_device_eval_batch_size=CONFIG["per_device_batch"],
        gradient_accumulation_steps=CONFIG["grad_accum"], num_train_epochs=CONFIG["epochs"],
        warmup_steps=CONFIG["warmup"], lr_scheduler_type="cosine", max_length=CONFIG["max_length"],
        logging_steps=5, logging_first_step=True, eval_strategy="steps",
        eval_steps=max(1, steps // 8), eval_on_start=True, save_strategy="no",
        bf16=DTYPE == torch.bfloat16, report_to="none", seed=CONFIG["seed"],
        gradient_checkpointing=CONFIG["gradient_checkpointing"], gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = DPOTrainer(model=load_merged_baseline(), ref_model=None, args=args,
                         train_dataset=Dataset.from_list(train_pairs), eval_dataset=Dataset.from_list(eval_pairs),
                         processing_class=tok, peft_config=lora_config)
    kept = (len(trainer.train_dataset), len(trainer.eval_dataset))
    print(f"Pairs TRL kept after tokenizing: {kept[0]} of {len(train_pairs)} train, {kept[1]} of {len(eval_pairs)} eval")
    if kept != (len(train_pairs), len(eval_pairs)):
        print("WARNING: some pairs were dropped because prompt + reply is longer than max_length. Raise max_length.")
    with timed(f"DPO training, {len(train_pairs)} pairs x {CONFIG['epochs']} epochs"):
        trainer.train()
    trainer.model.save_pretrained(dpo_path)
    pd.DataFrame(trainer.state.log_history).to_csv(log_path, index=False)
    print("Saved the DPO adapter to", dpo_path, "and the training log to", log_path)
    model = trainer.model
    del trainer
    free()

model.eval()
model.config.use_cache = True
tok.padding_side = "left"   # for generation"""),

(CODE, r"""# Training curves, read from the saved log
if os.path.exists(log_path):
    log = pd.read_csv(log_path)
    cols = ["step", "loss", "rewards/accuracies", "rewards/margins", "logps/chosen", "logps/rejected"]
    tr = log[[c for c in cols if c in log.columns]].dropna(subset=["loss"]) if "loss" in log.columns else None
    ev = log[["step"] + [c for c in log.columns if c.startswith("eval_")]].dropna(subset=["eval_loss"])
    if tr is not None:
        print("Training (every 5 steps):")
        print(tr.round(3).to_string(index=False))
    keep = ["step", "eval_loss", "eval_rewards/accuracies", "eval_rewards/margins", "eval_logps/chosen", "eval_logps/rejected"]
    print("\nEval pairs:")
    print(ev[[c for c in keep if c in ev.columns]].round(3).to_string(index=False))
    if len(ev) > 1:
        first, last = ev.iloc[0], ev.iloc[-1]
        print(f"\nEval preference accuracy: {first['eval_rewards/accuracies']:.2f} -> {last['eval_rewards/accuracies']:.2f}; "
              f"chosen log-prob: {first['eval_logps/chosen']:.1f} -> {last['eval_logps/chosen']:.1f}")"""),

(MD, r"""## 4. Read some replies before and after DPO
The same eval prompts, answered by the baseline (DPO adapter off) and by the DPO tutor (adapter on). Read these
before the full test run: DPO should aim more at the student's mistake without giving away the answer or drifting
into odd text."""),

(CODE, r"""@torch.no_grad()
def generate(msgs_list, adapter=True):
    out = []
    ctx = contextlib.nullcontext() if adapter else model.disable_adapter()
    with ctx:
        for i in range(0, len(msgs_list), CONFIG["gen_batch_size"]):
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                     for m in msgs_list[i:i + CONFIG["gen_batch_size"]]]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            gen = model.generate(**enc, max_new_tokens=CONFIG["max_new_tokens"], do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            out += [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]
    return out


look = eval_pairs[:10]
before, after = generate([p["prompt"] for p in look], adapter=False), generate([p["prompt"] for p in look])
for p, b, a in zip(look, before, after):
    print("Student: ", p["prompt"][-1]["content"][:250])
    print("Baseline:", b[:300])
    print("DPO:     ", a[:300])
    print("Chosen (training target):", p["chosen"][0]["content"][:200])
    print("-" * 100)"""),

(MD, r"""## 5. Generate on all test turns
Same turns, prompt (with the profile line, as in profile prompting) and greedy decoding as the other strategies.
Saved to Drive in chunks of 320 turns, so after a disconnect a re-run continues where it stopped (training is not
repeated: the adapter is already saved). Once all turns are done, a re-run loads the saved replies."""),

(CODE, r"""pred_path = P + f"{CONFIG['out_name']}_predictions.csv"
part_path = P + f"{CONFIG['out_name']}_predictions_partial.jsonl"
items = test_examples
if os.path.exists(pred_path) and not CONFIG["retrain"] and len(pd.read_csv(pred_path)) == len(items):
    preds = pd.read_csv(pred_path)["pred_dpo"].fillna("").astype(str).tolist()
    print("Loaded saved test replies from", pred_path)
else:
    done = {}
    if os.path.exists(part_path):
        if already:   # same saved adapter: keep the replies generated before the disconnect
            with open(part_path) as f:
                done = {r["i"]: r["pred"] for r in map(json.loads, f)}
        else:         # the adapter was just (re)trained: older replies belong to another adapter
            os.remove(part_path)
    todo = [i for i in range(len(items)) if i not in done]
    print(f"Test replies already saved: {len(done)}; {len(todo)} to go")
    with timed(f"DPO replies, {len(todo)} test turns"):
        for s in range(0, len(todo), 320):
            idx = todo[s:s + 320]
            out = generate([build_messages(items[i], CONFIG["include_profile"]) for i in idx])
            with open(part_path, "a") as f:
                f.writelines(json.dumps({"i": i, "pred": p}) + "\n" for i, p in zip(idx, out))
            done.update(zip(idx, out))
            print(f"  {len(done)}/{len(items)} test turns")
    preds = [done[i] for i in range(len(items))]
    pd.DataFrame({"conv_id": [e["conv_id"] for e in items], "qid": [e["qid"] for e in items],
                  "turn_index": [e["turn_index"] for e in items], "target": [e["target"] for e in items],
                  "student_message": [e["history"][-1]["text"] for e in items], "pred_dpo": preds}
                 ).to_csv(pred_path, index=False)
    print("Saved", pred_path)
print(f"Empty replies: {sum(not p for p in preds)} of {len(preds)}")"""),

(MD, r"""## 6. Score with the shared metrics
Same metrics and settings as the other strategy notebooks: answer leakage, asks a question, average words, sBLEU,
BERTScore (raw and rescaled, DeBERTa-large-MNLI) and KF1. The baseline and profile prompting rows are re-scored on
exactly the same turns, when their prediction files line up. Profile prompting is the closest comparison: same
prompt, no DPO."""),

(CODE, r"""NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def words(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def unigram_f1(pred, ref):
    p, r = Counter(words(pred)), Counter(words(ref))
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


def last_number(s):
    nums = NUM_RE.findall(str(s).replace(",", ""))
    return nums[-1] if nums else None


def leaks_answer(pred, question, ground_truth):
    ans = last_number(ground_truth)
    if ans is None or ans in NUM_RE.findall(str(question).replace(",", "")):
        return None
    return ans in NUM_RE.findall(str(pred).replace(",", ""))


def behavior_metrics(preds, items):
    leaks = [leaks_answer(p, e["question"], e["ground_truth"]) for p, e in zip(preds, items)]
    leaks = [x for x in leaks if x is not None]
    return {"answer leakage": float(np.mean(leaks)) if leaks else float("nan"),
            "leak-checkable items": len(leaks),
            "asks a question": float(np.mean(["?" in p for p in preds])),
            "avg words": float(np.mean([len(words(p)) for p in preds]))}


def text_metrics(preds, refs, problems, bertscore_model="microsoft/deberta-large-mnli"):
    import sacrebleu
    import bert_score.utils as bu
    from bert_score import score as bertscore
    if not getattr(bu, "_capped", False):   # same 512-token cap as the other notebooks
        orig = bu.get_tokenizer
        def capped(model_type, use_fast=False):
            t = orig(model_type, use_fast)
            t.model_max_length = 512
            return t
        bu.get_tokenizer = capped
        import sys
        sys.modules["bert_score.score"].get_tokenizer = capped
        bu._capped = True
    kw = {"lang": "en", "verbose": False, "model_type": bertscore_model}
    _, _, f_raw = bertscore(preds, refs, rescale_with_baseline=False, **kw)
    _, _, f_resc = bertscore(preds, refs, rescale_with_baseline=True, **kw)
    return {"sBLEU": sacrebleu.corpus_bleu(preds, [refs]).score,
            "BERTScore (raw)": float(f_raw.mean()) * 100,
            "BERTScore (rescaled)": float(f_resc.mean()) * 100,
            "KF1": float(np.mean([unigram_f1(p, q) for p, q in zip(preds, problems)])) * 100}


def score(label, preds, items, text=True):
    row = {"model": label, "test turns": len(items), **behavior_metrics(preds, items)}
    if text:
        row.update(text_metrics(preds, [e["target"] for e in items], [e["question"] for e in items]))
    return row


def aligned(path, col):
    # The column from another strategy's predictions file, if its rows are the same turns in the same order.
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path).fillna("")
    if col not in d.columns or len(d) < len(items):
        return None
    if all(str(d["target"].iloc[e["pos"]]).strip() == str(e["target"]).strip() for e in items):
        return [str(d[col].iloc[e["pos"]]) for e in items]
    print("Rows do not line up, skipping:", path)
    return None


comparisons = {"Qwen + LoRA baseline": (P + "baseline_predictions.csv", "pred_baseline"),
               "Profile prompting": (P + "profile_full_predictions.csv", "Profile prompting")}
if CONFIG["out_name"] != "dpo":   # an earlier DPO run, for comparison
    comparisons["DPO v1 (beta 0.1)"] = (P + "dpo_predictions.csv", "pred_dpo")
results = []
with timed("Scoring"):
    for label, (path, col) in comparisons.items():
        other = aligned(path, col)
        if other is not None:
            results.append(score(label + " (same turns)", other, items, text=not CONFIG["local_test"]))
    results.append(score(CONFIG["label"], preds, items, text=not CONFIG["local_test"]))
table = pd.DataFrame(results).set_index("model")
print(table.round(3).to_string())"""),

(MD, r"""## 7. Save the results and the compute report
For the personalization judge, add the line printed below to `prediction_files` in `mathdial_judge_score_all.ipynb`.
For the first DPO run it was:

```python
f"{PROJECT}/dpo_predictions.csv": {"pred_dpo": "DPO (misconception targeting)"},
```"""),

(CODE, r"""table.to_csv(P + f"{CONFIG['out_name']}_results.csv")
log = pd.DataFrame(compute_log)
log.to_csv(P + f"{CONFIG['out_name']}_compute.csv", index=False)
print("Saved to", P, ":", [f"{CONFIG['out_name']}_{s}.csv" for s in ("predictions", "results", "compute", "train_log")])
print("\nLine for prediction_files in mathdial_judge_score_all.ipynb:")
print(f'f"{{PROJECT}}/{CONFIG["out_name"]}_predictions.csv": {{"pred_dpo": "{CONFIG["label"]}"}},')
if not log.empty:
    hours = log["minutes"].sum() / 60
    price = CONFIG["gpu_price_per_hour"]
    print(log.to_string(index=False))
    print(f"Total: {hours:.2f} GPU hours on {GPU_NAME}" + (f" = ${hours * price:.2f}" if price else ""))"""),
]


def to_source(text):
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def main():
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": to_source(src)}
        if kind == CODE:
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "train_dpo.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
