"""Build dpo/build_dpo_pairs.ipynb from the cells below, inlining pair_rules.py verbatim.

Run after editing pair_rules.py or any cell:  python dpo/make_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).parent

MD, CODE = "markdown", "code"

CELLS = [
(MD, r"""# Strategy 3: DPO preference pairs (misconception targeting)

**10-423 course project: Comparing Personalization Strategies for LLM-Based Math Tutors**

**Goal.** Build the (chosen, rejected) reply pairs that DPO trains on. Both replies answer the same student turn;
the chosen one targets *this* student's mistake, the rejected one does not. Training happens in a separate notebook.

**What this notebook does**
1. Picks training turns where there is a misconception to target (Rule 1).
2. Samples several candidate replies per turn from the fine-tuned baseline, with the student's profile in the prompt (Rule 2).
3. Checks the DPO judge against our 50 human-graded replies, with the same pass bar as the evaluation judge (optional).
4. Scores every candidate with the **DPO judge** on our rubric (c, T, G, B), plus the rule-based leakage check (Rule 3).
5. Picks the chosen and rejected reply for each turn (Rules 4-6).
6. Re-scores T for the chosen and rejected replies and drops pairs where the judge disagrees with itself (Rule 7).
7. Saves train/eval pair files for TRL's `DPOTrainer`, a stats table, and a 50-pair spot-check sheet (Rule 8).

**The DPO judge is not our evaluation judge.** Our evaluation judge is GPT-6 Luna. If the same judge picked the
training pairs and graded the results, DPO could learn that judge's quirks and look better than it is. So the DPO
judge is a different model, using the **same rubric, rules and input format** as the evaluation judge, with
correctness (c) checked in its own prompt as in Section 5.1.

**Two ways to run the DPO judge** (`judge_backend`):
- `"api"` (default): a hosted model through any OpenAI-compatible API (OpenRouter, Together, Fireworks, a provider's
  own endpoint, ...). Fast, runs many requests at once, no GPU memory. Put the key in a Colab secret (key icon in the
  left sidebar) named as in `api_key_secret`, and set `api_model`.
- `"hf"`: an open model from Hugging Face on the Colab GPU (`judge_model`). Mistral-Small-24B in 4-bit on a 40 GB
  A100 failed our check (Spearman 0.46, kappa 0.03) and took ~2.8 s per reply.

**Train split only.** No test turns are used here.

**Every threshold is in `CONFIG["rules"]`.** These are the team's research decisions (Midway Plan, "Draft DPO pair rules").

**How to run.** Runtime > Change runtime type > GPU (section 4 runs the 1.5B tutor). Run the install cell, then
Runtime > Restart session, then Runtime > Run all. Check the judge result in section 5 before the scoring in
section 6. Candidates and scores are saved to Drive as they are made, so if Colab disconnects, re-run all and it
continues where it stopped."""),

(CODE, r"""!pip -q install "transformers==5.22.1" "trl==1.17.1" "peft" "accelerate" "datasets" "pandas" "scikit-learn" "scipy" "bitsandbytes" "openai"
# Colab ships an old torchao that makes peft crash; we do not use it.
!pip -q uninstall -y torchao"""),

(MD, r"""## 0. Settings"""),

(CODE, r"""CONFIG = {
    "seed": 0,
    "local_test": False,            # True = tiny models and 4 turns, to check the notebook runs end to end
    "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "baseline_dir": "/content/drive/MyDrive/mathdial_project/qwen_baseline_lora",
    "out_dir": "/content/drive/MyDrive/mathdial_project/dpo_pairs",
    "max_history_turns": 12,        # same as the baseline notebook
    "include_profile": True,        # DPO gets the student's profile (Profile given: correct)

    # Rule 2: candidates
    "n_candidates": 6,
    "temperature": 0.9, "top_p": 1.0,   # Rule 2: temperature 0.9, no other truncation
    "max_new_tokens": 160,
    "gen_batch_size": 8,            # prompts per batch (each makes n_candidates replies)

    # Rule 3: the DPO judge. DECISION: which model. It must not be the evaluation judge (GPT-6 Luna) or the
    # tutor's model family (Qwen), and it must pass the check in section 5.
    "judge_backend": "api",         # "api" = hosted model (OpenAI-compatible API); "hf" = Hugging Face model on this GPU
    # -- "api" settings --
    "api_base_url": "https://ktaebuny--ep-deepseek-v4-1-flash-1017-server.us-west.modal.direct/v1",   # Modal DeepSeek
    "api_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",   # DECISION: the judge's model ID, copied exactly from the provider
    "api_key_secret": "DPO_JUDGE_API_KEY",            # name of the Colab secret that holds the API key
    # DeepSeek V4.1 Flash can think before answering. Thinking on: ~1,100 tokens a call (about 4x the cost).
    # Thinking off ({"thinking": False}): ~70 tokens a call; its check gave Spearman 0.60, kappa 0.37.
    "api_extra_body": {"chat_template_kwargs": {"thinking": True}},
    "api_workers": 16,              # requests in flight at once; lower it (e.g. to 8) if you hit rate limits
    # -- "hf" settings --
    "judge_model": "mistralai/Mistral-Small-24B-Instruct-2501",   # failed our check in 4-bit (Spearman 0.46)
    "judge_4bit": "auto",           # "auto" = 4-bit (NF4) when the GPU has < 60 GB (a 24B judge needs ~48 GB in bf16)
    "judge_batch_size": 16,
    "judge_max_new_tokens": 4000,   # T/G/B answer, including any thinking (the answer itself is ~70 tokens)
    "c_max_new_tokens": 4000,       # c answer, including any thinking
    "rescore_temperature": 0.7,     # Rule 7 re-scores T with sampling, so a second opinion can differ
    "weights": {"T": 0.5, "G": 0.3, "B": 0.2},   # S = c * (0.5 T + 0.3 G + 0.2 B)

    # Optional check of the DPO judge on the 50 human-graded replies (same pass bar as the evaluation judge)
    "validate_judge": True,
    "labels_dir": "/content/drive/MyDrive/mathdial_project/human_labels",   # labels_<name>.csv
    "pass_bar": 0.6,

    # Rules 1 and 4-7. DECISIONS for the team.
    "rules": {
        "skip_solved_turns": True,      # skip turns after the student already stated the final answer
        "skip_generic_target": False,   # skip turns where the human teacher's reply was 'generic'
        "max_turns_per_dialogue": 2,
        "max_turns": 3000,              # total turns to sample candidates for (None = all eligible)
        "chosen_min_T": 4,
        "rejected_max_T": 2,
        "min_T_gap": 2,
        "max_length_ratio": 0.3,        # rejected word count within +-30% of chosen
        "allow_easy_pairs": True,       # rejected may be wrong or leak if no correct one qualifies...
        "max_easy_frac": 0.2,           # ...but such pairs are at most 20% of the final set
        "max_T_disagreement": 1,        # Rule 7: drop a pair if a re-scored T moves by more than this
        # v2 (Dec 1): the v1 DPO model leaked the answer in 26% of test turns (baseline 6%), mostly by writing out the
        # correct calculation. So the chosen reply must also have G >= 4 (G = 1 is "gives the answer away") and must
        # not write out a calculation ("40+20=60"). Remove both lines to get the v1 rules back.
        "chosen_min_G": 4,
        "chosen_no_working": True,
    },
    "pairs_tag": "_v2",             # suffix on the saved pair files (pairs_train_v2.jsonl, ...); v1 files have none
    "dpo_eval_frac": 0.1,           # share of dialogues held out as DPO eval pairs
    "spot_check_n": 50,
    "gpu_price_per_hour": None,
}

if CONFIG["local_test"]:
    CONFIG.update({"model_name": "Qwen/Qwen2.5-0.5B-Instruct", "baseline_dir": None, "judge_backend": "hf",
                   "judge_model": "Qwen/Qwen2.5-0.5B-Instruct", "out_dir": "dpo_pairs_local_test",
                   "n_candidates": 3, "gen_batch_size": 2, "judge_batch_size": 4, "max_new_tokens": 40,
                   "spot_check_n": 5, "labels_dir": "human_labels_local_test"})
    CONFIG["rules"]["max_turns"] = 4

assert CONFIG["judge_backend"] in ("api", "hf"), 'judge_backend must be "api" or "hf"'
JUDGE_NAME = CONFIG["api_model"] if CONFIG["judge_backend"] == "api" else CONFIG["judge_model"]
assert JUDGE_NAME, 'Set CONFIG["api_model"] to the DPO judge model ID (or use judge_backend "hf").'
if not CONFIG["local_test"]:
    # The DPO judge must not be the evaluation judge (GPT-6 Luna) or the tutor's own family (Qwen).
    assert not any(s in JUDGE_NAME.lower() for s in ("luna", "qwen")), \
        "Pick a DPO judge that is independent of the evaluation judge and of the Qwen tutor."
    if "gpt" in JUDGE_NAME.lower():
        print(f"Note: {JUDGE_NAME} comes from the same vendor as the evaluation judge (GPT-6 Luna). "
              "Say so in the write-up as a limitation.")
    from google.colab import drive
    drive.mount("/content/drive")
print("DPO judge:", JUDGE_NAME, f"({CONFIG['judge_backend']})")"""),

(CODE, r"""# Where is mathdial_project? (A Drive shortcut also shows up as /content/drive/MyDrive/mathdial_project.)
!find /content/drive/MyDrive -maxdepth 5 -name mathdial_project 2>/dev/null"""),

(CODE, r"""# How many turns to use. max_turns: turns that get candidate replies (section 4; 2000 are generated).
# score_turns: how many of those to score and pair (~$2.5 of DeepSeek per 1,000 replies with thinking on, 6 replies a
# turn). Turns already scored are kept first, so no judge call is wasted; None scores all max_turns.
# Keep max_turns at 2000: a different max_turns picks a different random set of turns.
if not CONFIG["local_test"]:
    CONFIG["rules"]["max_turns"] = 2000
    CONFIG["score_turns"] = 1000"""),

(MD, r"""## 1. Load MathDial training dialogues

Same parsing as the baseline notebook, with one addition: `dialogue_id`. We need it because `qid` is the
*problem* ID and 755 training problems appear in more than one dialogue, so `(qid, turn_index)` is not unique."""),

(CODE, r"""import gc, json, os, random, re, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset

random.seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"]); torch.manual_seed(CONFIG["seed"])
OUT = Path(CONFIG["out_dir"]); OUT.mkdir(parents=True, exist_ok=True)

df_train = load_dataset("eth-nlped/mathdial")["train"].to_pandas()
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
    rows = []
    for d_id, (_, r) in enumerate(df.iterrows()):
        turns = parse_conversation(r["conversation"])
        for i, t in enumerate(turns):
            if t["speaker"] != "Teacher" or i == 0 or turns[i - 1]["speaker"] != "Student":
                continue
            rows.append({"dialogue_id": d_id, "qid": r["qid"], "question": r["question"],
                         "ground_truth": r["ground_truth"],
                         "student_incorrect_solution": r["student_incorrect_solution"],
                         "student_profile": r["student_profile"], "history": turns[:i],
                         "turn_index": i, "target": t["text"], "target_act": t["act"]})
    return rows


train_examples = make_examples(df_train)
key = lambda e: f"{e['dialogue_id']}:{e['turn_index']}"
print(f"{len(df_train)} training dialogues, {len(train_examples)} teacher turns")"""),

(MD, r"""## 2. Pair rules

Copied unchanged from `dpo/pair_rules.py` in our repo, where each rule has unit tests on small hand-checked cases."""),

(CODE, "__PAIR_RULES__"),

(CODE, r"""GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU/MPS"
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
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


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def append_jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def free():
    # Call after `del model` so the GPU memory is actually released.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()"""),

(MD, r"""## 3. Rule 1: pick turns"""),

(CODE, r"""turns, drop_reasons = select_turns(train_examples, CONFIG["rules"], seed=CONFIG["seed"])
print(f"Turns kept: {len(turns)} from {len({e['dialogue_id'] for e in turns})} dialogues")
for reason, n in drop_reasons.most_common():
    print(f"  dropped ({reason}): {n}")"""),

(MD, r"""## 4. Rule 2: sample candidate replies from the fine-tuned baseline

`build_messages` is the baseline notebook's prompt, with the profile line added exactly as profile prompting does.
DPO must train on the same prompt format the model is evaluated with."""),

(CODE, r"""from transformers import AutoModelForCausalLM, AutoTokenizer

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
    if msgs[1]["role"] == "assistant":
        msgs.insert(1, {"role": "user", "content": "Hi, I need help with this problem."})
    return msgs


tok = AutoTokenizer.from_pretrained(CONFIG["model_name"])
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

cand_path = OUT / "candidates.jsonl"
done = {r["key"] for r in read_jsonl(cand_path)}
todo = [e for e in turns if key(e) not in done]
print(f"Candidates already saved for {len(done)} turns; {len(todo)} to go")

if todo:
    tutor = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=DTYPE, device_map="auto")
    if CONFIG["baseline_dir"]:
        from peft import PeftModel
        tutor = PeftModel.from_pretrained(tutor, CONFIG["baseline_dir"]).merge_and_unload()
    tutor.eval()
    K = CONFIG["n_candidates"]

    def sample(batch):
        # K replies per prompt. A batch of long prompts can run out of GPU memory (e.g. on a 16 GB T4): then split it
        # in half and try again, down to one prompt at a time. The replies are the same kind either way.
        texts = [tok.apply_chat_template(build_messages(e, CONFIG["include_profile"]), tokenize=False,
                                         add_generation_prompt=True) for e in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(tutor.device)
        try:
            gen = tutor.generate(**enc, do_sample=True, temperature=CONFIG["temperature"], top_p=CONFIG["top_p"],
                                 num_return_sequences=K, max_new_tokens=CONFIG["max_new_tokens"],
                                 pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            gen = None
        if gen is None:
            del enc
            free()
            half = len(batch) // 2
            return sample(batch[:half]) + sample(batch[half:])
        outs = [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]
        return [outs[j * K:(j + 1) * K] for j in range(len(batch))]

    with timed(f"Sampling {K} candidates for {len(todo)} turns"), torch.no_grad():
        for i in range(0, len(todo), CONFIG["gen_batch_size"]):
            batch = todo[i:i + CONFIG["gen_batch_size"]]
            append_jsonl(cand_path, [{"key": key(e), "candidates": c} for e, c in zip(batch, sample(batch))])
            if (i // CONFIG["gen_batch_size"]) % 25 == 0:
                print(f"  {i + len(batch)}/{len(todo)} turns")
    del tutor
    free()

candidates = {r["key"]: r["candidates"] for r in read_jsonl(cand_path)}
print(f"Candidates for {len(candidates)} turns")

# A saved judge row counts if both calls answered. (Older versions saved a failed call as an empty answer.)
answered = lambda r: r.get("ok") or (bool(r["raw_tgb"]) and bool(r["raw_c"]))
if CONFIG.get("score_turns") and CONFIG["score_turns"] < len(turns):
    # Score only some turns: those with the most replies already scored first, then the rest in file order.
    n_done = Counter(k for k, _ in {(r["key"], r["i"]) for r in read_jsonl(OUT / "scores_pass1.jsonl") if answered(r)})
    order = {k: j for j, k in enumerate(candidates)}
    ranked = sorted((e for e in turns if key(e) in order), key=lambda e: (-n_done[key(e)], order[key(e)]))
    keep = {key(e) for e in ranked[:CONFIG["score_turns"]]}
    turns = [e for e in turns if key(e) in keep]
    print(f"Scoring {len(turns)} turns; {sum(n_done[k] > 0 for k in keep)} of them already have scores")
ex = turns[0]
print("\nExample turn. Student:", ex["history"][-1]["text"][:200])
for c in candidates[key(ex)]:
    print(" -", c[:200])"""),

(MD, r"""## 5. The DPO judge, and a check against our human grades

The DPO judge uses the evaluation judge's exact prompts and input format (copied unchanged from
`mathdial_judge_score_all.ipynb`, prompt "two-call-report", the setup GPT-6 Luna was validated with). As there, it makes
two calls per reply: one with the report's rubric for T, G and B (it names the student's current mistake first), and
one that checks only correctness c. Greedy decoding, so the same reply always gets the same score.

Before scoring thousands of candidates, we grade the same 50 replies we graded by hand and use the evaluation
judge's pass bar (Spearman on S and mean quadratic-weighted kappa on T, G, B, both >= 0.6). Agreement is measured
exactly as in `mathdial_judge_score_all.ipynb`: the judge against each of us separately, then averaged over graders.
So the numbers are comparable with the evaluation judge (GPT-6 Luna: Spearman 0.81, kappa 0.48) and with our own
agreement (Spearman 0.83, kappa 0.57). The judge's grades are saved, so re-running this cell does not call the judge again.
If the DPO judge is far below that, change `api_model` (or `judge_model`) and re-run this section before going on."""),

(CODE, r"""from concurrent.futures import ThreadPoolExecutor
from transformers import AutoModelForCausalLM, AutoTokenizer   # also here, so this section runs without section 4

judge = None          # the "hf" judge model, loaded on first use
api_client = None     # the "api" client, made on first use
by_key = {key(e): e for e in turns}
JUDGE_PROMPTS = {"tgb": (JUDGE_TGB_SYSTEM, CONFIG["judge_max_new_tokens"]),
                 "c": (JUDGE_C_SYSTEM, CONFIG["c_max_new_tokens"])}
if CONFIG["judge_backend"] == "hf":
    judge_tok = AutoTokenizer.from_pretrained(CONFIG["judge_model"])
    judge_tok.padding_side = "left"
    if judge_tok.pad_token is None:
        judge_tok.pad_token = judge_tok.eos_token


def api_key():
    try:
        from google.colab import userdata
        return userdata.get(CONFIG["api_key_secret"])
    except ImportError:   # not on Colab
        return os.environ[CONFIG["api_key_secret"]]


EMPTY_ANSWERS = []


BILLING_WORDS = ("spend limit", "payment method", "credits", "billing", "quota")


def api_ask(system, user, max_new, temperature, tries=6):
    # One judge call. Retries with backoff on rate limits and network errors; None if it keeps failing, so the
    # reply is not saved and a re-run asks again. A billing refusal stops the run at once instead of retrying.
    for attempt in range(tries):
        try:
            extra = {"extra_body": CONFIG["api_extra_body"]} if CONFIG.get("api_extra_body") else {}
            r = api_client.chat.completions.create(
                model=CONFIG["api_model"], max_tokens=max_new, temperature=temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
            text = r.choices[0].message.content or ""
            if not text.strip() and not EMPTY_ANSWERS:   # say why once, e.g. a thinking model ran out of tokens
                msg = r.choices[0].message
                thought = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                print(f"  Empty judge answer: finish_reason={r.choices[0].finish_reason!r}, usage={r.usage}, "
                      f"reasoning text {len(thought)} chars. If finish_reason is 'length', the model used its "
                      f"tokens on thinking: set CONFIG['api_extra_body'] to turn thinking off.")
            if not text.strip():
                EMPTY_ANSWERS.append(1)
            return text
        except Exception as err:
            if any(w in str(err).lower() for w in BILLING_WORDS):
                raise RuntimeError(f"The API refused the call for billing reasons, so the run stops here: {err}. "
                                   "Everything scored so far is saved. Fix the billing or lower max_turns, "
                                   "then re-run this cell.") from None
            if attempt == tries - 1:
                print(f"  judge call failed {tries} times; it is not saved and a re-run retries it: {err!r}"[:300])
                return None
            time.sleep(min(60, 2 ** attempt))


def run_judge_api(kind, user_messages, sample=False):
    global api_client
    if api_client is None:
        from openai import OpenAI
        api_client = OpenAI(base_url=CONFIG["api_base_url"], api_key=api_key())
    system, max_new = JUDGE_PROMPTS[kind]
    temperature = CONFIG["rescore_temperature"] if sample else 0.0   # 0 = greedy, as the "hf" judge
    with ThreadPoolExecutor(CONFIG["api_workers"]) as pool:   # map keeps the input order
        return list(pool.map(lambda u: api_ask(system, u, max_new, temperature), user_messages))


def judge_load_kwargs():
    # On a 40 GB A100 the 24B judge only fits in 4-bit. Report it in the write-up if used.
    use_4bit = CONFIG["judge_4bit"]
    if use_4bit == "auto":
        use_4bit = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 60e9
    print(f"Loading DPO judge {CONFIG['judge_model']} in {'4-bit (NF4)' if use_4bit else str(DTYPE)}")
    if not use_4bit:
        return {}
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_compute_dtype=DTYPE)}


def judge_prompt(system, user):
    try:
        return judge_tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                             tokenize=False, add_generation_prompt=True)
    except Exception:   # some chat templates (e.g. Gemma) reject a system message
        return judge_tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}],
                                             tokenize=False, add_generation_prompt=True)


def run_judge(kind, user_messages, sample=False):
    # kind: "tgb" or "c". Returns the judge's raw answer for each message.
    if CONFIG["judge_backend"] == "api":
        return run_judge_api(kind, user_messages, sample)
    global judge
    if judge is None:
        judge = AutoModelForCausalLM.from_pretrained(CONFIG["judge_model"], dtype=DTYPE, device_map="auto",
                                                     **judge_load_kwargs()).eval()
    system, max_new = JUDGE_PROMPTS[kind]
    kw = {"do_sample": True, "temperature": CONFIG["rescore_temperature"]} if sample else {"do_sample": False}
    out = []
    for i in range(0, len(user_messages), CONFIG["judge_batch_size"]):
        texts = [judge_prompt(system, u) for u in user_messages[i:i + CONFIG["judge_batch_size"]]]
        enc = judge_tok(texts, return_tensors="pt", padding=True).to(judge.device)
        with torch.no_grad():
            gen = judge.generate(**enc, max_new_tokens=max_new, pad_token_id=judge_tok.pad_token_id, **kw)
        out += judge_tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def S_of(df):
    w = CONFIG["weights"]
    return df["c"] * (w["T"] * df["T"] + w["G"] * df["G"] + w["B"] * df["B"])


import glob, hashlib
from IPython.display import display
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score


# Copied from mathdial_judge_score_all.ipynb, so our numbers are comparable with the evaluation judge's.
def agreement(a, b):
    # Agreement between two graders on the items both graded.
    items = a.index.intersection(b.index)
    a, b = a.loc[items], b.loc[items]
    row = {"items": len(items),
           "c: kappa": cohen_kappa_score(a["c"], b["c"]),
           "c: % same": 100 * (a["c"] == b["c"]).mean()}
    for k in ["T", "G", "B"]:
        row[f"{k}: weighted kappa"] = cohen_kappa_score(a[k], b[k], weights="quadratic", labels=[1, 2, 3, 4, 5])
        row[f"{k}: Spearman"] = spearmanr(a[k], b[k]).statistic
    row["mean kappa (T,G,B)"] = np.mean([row[f"{k}: weighted kappa"] for k in ["T", "G", "B"]])
    row["S: Spearman"] = spearmanr(S_of(a), S_of(b)).statistic
    return row


label_paths = sorted(glob.glob(f"{CONFIG['labels_dir']}/labels_*.csv"))
if CONFIG["validate_judge"] and label_paths:
    sheets = {Path(p).stem.replace("labels_", ""): pd.read_csv(p).sort_values("item").reset_index(drop=True)
              for p in label_paths}
    sheet = next(iter(sheets.values()))
    for n, d in sheets.items():   # same check as the team notebook: every sheet grades the same replies
        assert (d["item"].values == sheet["item"].values).all(), f"{n}: item numbers differ from the first sheet"
        assert (d["reply"].astype(str).str.strip().values == sheet["reply"].astype(str).str.strip().values).all(), \
            f"{n}: replies differ from the first sheet"
    # The judge's grades are saved per judge and prompt version, so re-running this cell costs nothing.
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", JUDGE_NAME)
    # The id covers the prompts and request settings (e.g. thinking on or off), so each judge setup keeps its own file.
    setup = JUDGE_TGB_SYSTEM + JUDGE_C_SYSTEM + CONFIG["judge_backend"] + json.dumps(CONFIG.get("api_extra_body"))
    prompt_id = hashlib.md5(setup.encode()).hexdigest()[:8]
    grades_path = OUT / f"dpo_judge_check_{safe}_{prompt_id}.csv"
    saved = pd.read_csv(grades_path) if grades_path.exists() else None
    if saved is not None and len(saved) == len(sheet) and not saved[["c", "T", "G", "B"]].isna().any().any():
        judged = pd.read_csv(grades_path)
        print("Reusing saved judge grades from", grades_path, "(only kept when every answer was readable)")
    else:
        msgs = [judge_message(r.problem, r.solution, r.student_attempt, r.profile, r.conversation, r.reply)
                for r in sheet.itertuples()]
        with timed(f"DPO judge check on {len(msgs)} human-graded replies"):
            tgb, cs = run_judge("tgb", msgs), run_judge("c", msgs)
        tgb, cs = [t or "" for t in tgb], [c or "" for c in cs]   # a failed call counts as unreadable here
        judged = pd.DataFrame([{"item": it, **(combine_scores(parse_c(c), parse_tgb(t)) or {}),
                                "tgb_output": t, "c_output": c} for it, t, c in zip(sheet["item"], tgb, cs)],
                              columns=["item", "c", "T", "G", "B", "tgb_output", "c_output"])
        judged.to_csv(grades_path, index=False)
    J = judged.set_index("item")[["c", "T", "G", "B"]].dropna().astype(int)
    print(f"Unreadable judge answers: {len(sheet) - len(J)} of {len(sheet)}. Example:\n"
          f"{str(judged['tgb_output'].iloc[0])[:300]}\n{str(judged['c_output'].iloc[0])[:200]}")
    humans = {n: d.set_index("item")[["c", "T", "G", "B"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int)
              for n, d in sheets.items()}
    if len(J) < 10:
        print("Too few readable answers to measure agreement: fix the judge model or prompt before going on.")
    else:
        # As in the team notebook: agreement with each grader separately, then the mean over graders.
        names = list(humans)
        rows = [{"pair": f"judge vs {n}", **agreement(J, humans[n])} for n in names]
        rows += [{"pair": f"{names[i]} vs {names[k]} (human-human)", **agreement(humans[names[i]], humans[names[k]])}
                 for i in range(len(names)) for k in range(i + 1, len(names))]
        agree = pd.DataFrame(rows).set_index("pair")
        display(agree.round(2))
        jrows = agree[agree.index.str.startswith("judge vs")]
        hrows = agree[agree.index.str.contains("human-human")]
        kappa, rho = float(jrows["mean kappa (T,G,B)"].mean()), float(jrows["S: Spearman"].mean())
        c_same = float(jrows["c: % same"].mean())
        bar = CONFIG["pass_bar"]
        print(f"DPO judge ({JUDGE_NAME}) vs humans, averaged over {len(jrows)} grader(s):")
        print(f"  mean weighted kappa on T, G, B: {kappa:.2f}   (need >= {bar})")
        print(f"  Spearman on S:                  {rho:.2f}   (need >= {bar})")
        print(f"  c: % same:                      {c_same:.0f}%")
        if len(hrows):
            print(f"  Human-human ceiling: kappa {hrows['mean kappa (T,G,B)'].mean():.2f}, "
                  f"Spearman on S {hrows['S: Spearman'].mean():.2f}, c: % same {hrows['c: % same'].mean():.0f}%")
        print("  Evaluation judge (GPT-6 Luna), same method: Spearman 0.81, kappa 0.48, c % same 94%")
        print("RESULT:", "PASS" if kappa >= bar and rho >= bar else
              "BELOW THE BAR on " + " and ".join(n for n, v in [("kappa", kappa), ("Spearman", rho)] if v < bar))
        # one file per judge, so earlier checks are kept for the write-up
        json.dump({"judge_model": JUDGE_NAME, "backend": CONFIG["judge_backend"], "prompt_id": prompt_id, "api_extra_body": CONFIG.get("api_extra_body"),
                   "method": "per-grader agreement averaged over graders (team agreement())",
                   "spearman_S": rho, "mean_kappa_TGB": kappa, "c_pct_same": c_same, "n": len(J),
                   "per_grader": jrows.reset_index().to_dict("records")},
                  open(OUT / f"dpo_judge_check_{safe}_{prompt_id}.json", "w"), indent=2, default=float)
else:
    print("Judge check skipped (validate_judge is off or no labels_<name>.csv in", CONFIG["labels_dir"], ")")"""),

(CODE, r"""# Score distributions: judge vs our grades. A judge that gives almost everything T = 4 cannot rank candidates.
if CONFIG["validate_judge"] and label_paths and len(J) >= 10:
    H = pd.concat(humans.values())
    for k in ["c", "T", "G", "B"]:
        rho_k = np.mean([agreement(J, g)[f"{k}: Spearman"] if k != "c" else
                         spearmanr(J.loc[J.index.intersection(g.index), k],
                                   g.loc[J.index.intersection(g.index), k]).statistic for g in humans.values()])
        print(f"{k}: judge {J[k].value_counts().sort_index().to_dict()} | "
              f"humans {H[k].value_counts().sort_index().to_dict()} | Spearman, mean over graders {rho_k:.2f}")"""),

(MD, r"""## 6. Rule 3: score every candidate with the DPO judge

Each candidate gets the T/G/B prompt and the c prompt. Replies with an unreadable answer are left out of pairing.
Leakage uses the same rule as our evaluation (`leaks_answer`)."""),

(CODE, r"""score_path = OUT / "scores_pass1.jsonl"
scored = {(r["key"], r["i"]) for r in read_jsonl(score_path) if answered(r)}
jobs = [(k, i, by_key[k], c) for k, cands in candidates.items() if k in by_key
        for i, c in enumerate(cands) if (k, i) not in scored]
print(f"Judge scores already saved: {len(scored)}; {len(jobs)} to go")

if jobs:
    with timed(f"DPO judge pass 1, {len(jobs)} replies x 2 prompts"):
        step = CONFIG["judge_batch_size"] * 20
        for i in range(0, len(jobs), step):
            part = jobs[i:i + step]
            msgs = [judge_message_for(e, c, CONFIG["max_history_turns"]) for _, _, e, c in part]
            raw_tgb, raw_c = run_judge("tgb", msgs), run_judge("c", msgs)
            # None = the call failed: not saved, so a re-run asks again. "" = the model answered nothing (e.g. it
            # thought past the token limit): saved as unreadable, so it is not paid for again.
            done = [(k, j, rt, rc) for (k, j, _, _), rt, rc in zip(part, raw_tgb, raw_c)
                    if rt is not None and rc is not None]
            append_jsonl(score_path, [{"key": k, "i": j, "raw_tgb": rt, "raw_c": rc, "ok": True,
                                       "scores": combine_scores(parse_c(rc), parse_tgb(rt))} for k, j, rt, rc in done])
            failed = len(part) - len(done)
            print(f"  {i + len(part)}/{len(jobs)} replies" + (f" ({failed} failed, not saved)" if failed else ""))

pass1 = {(r["key"], r["i"]): r["scores"] for r in read_jsonl(score_path) if answered(r)}
missing = sum((k, i) not in pass1 for k, cands in candidates.items() if k in by_key for i in range(len(cands)))
print(f"Unreadable judge answers: {sum(v is None for v in pass1.values())} of {len(pass1)}")
if missing:
    print(f"Not scored yet: {missing} replies. Their turns get no pair; re-run this cell to score them.")
first = next(r for r in read_jsonl(score_path) if answered(r))
print("Example T/G/B answer:", first["raw_tgb"][:300])
print("Example c answer:", first["raw_c"][:300])"""),

(MD, r"""## 7. Rules 4-6: choose the chosen and rejected reply for each turn"""),

(CODE, r"""def candidate_records(k):
    e = by_key[k]
    recs = []
    for i, text in enumerate(candidates[k]):
        s = pass1.get((k, i))
        recs.append({"i": i, "text": text, "words": len(words(text)),
                     "leak": leaks_answer(text, e["question"], e["ground_truth"]),
                     "scores": dict(s) if s else None,
                     "S": weighted_score(s, CONFIG["weights"]) if s else None})
    return recs


pairs, skip = [], Counter()
for k in candidates:
    if k not in by_key:
        continue
    if any((k, i) not in pass1 for i in range(len(candidates[k]))):
        skip["not fully scored"] += 1
        continue
    chosen, rejected, why = select_pair(candidate_records(k), CONFIG["rules"])
    if chosen is None:
        skip[why] += 1
        continue
    e = by_key[k]
    pairs.append({"key": k, "dialogue_id": e["dialogue_id"], "qid": int(e["qid"]),
                  "turn_index": e["turn_index"], "pair_type": why, "chosen": chosen, "rejected": rejected})

print(f"Pairs before the consistency check: {len(pairs)} "
      f"({sum(p['pair_type'] == 'hard' for p in pairs)} hard, {sum(p['pair_type'] == 'easy' for p in pairs)} easy)")
for why, n in skip.most_common():
    print(f"  no pair ({why}): {n}")
all_T = [s["T"] for s in pass1.values() if s]
print("Judge T distribution over all candidates:", dict(sorted(Counter(all_T).items())))"""),

(MD, r"""## 8. Rule 7: re-score T for the chosen and rejected replies

Each chosen and rejected reply gets a second, sampled T/G/B score. If its T moves by more than
`max_T_disagreement`, the judge is unsure about that reply and we drop the pair. Then we cap easy pairs."""),

(CODE, r"""jobs = [(p, side) for p in pairs for side in ("chosen", "rejected")]
if jobs:
    with timed(f"DPO judge pass 2, {len(jobs)} replies"):
        raws = run_judge("tgb", [judge_message_for(by_key[p["key"]], p[side]["text"], CONFIG["max_history_turns"])
                                 for p, side in jobs], sample=True)
    for (p, side), raw in zip(jobs, raws):
        s2 = parse_tgb(raw or "")
        p[side]["scores"]["T2"] = s2["T"] if s2 else None
if judge is not None:
    judge = None
    free()

r = CONFIG["rules"]
kept = [p for p in pairs if all(p[s]["scores"]["T2"] is not None and consistent(p[s], r["max_T_disagreement"])
                                for s in ("chosen", "rejected"))]
print(f"Dropped as inconsistent or unparseable on re-score: {len(pairs) - len(kept)}")
final = cap_easy_pairs(kept, r["max_easy_frac"], seed=CONFIG["seed"]) if r["allow_easy_pairs"] else kept
print(f"Dropped by the easy-pair cap: {len(kept) - len(final)}")
print(f"Final pairs: {len(final)}")"""),

(MD, r"""## 9. Rule 8: save pairs, stats, and the spot-check sheet

File names end in `CONFIG["pairs_tag"]` (`_v2` now), so earlier pair sets are kept.
- `pairs_train.jsonl` / `pairs_eval.jsonl`: TRL conversational format (`prompt`, `chosen`, `rejected`). Eval pairs
  come from held-out dialogues, so the DPO eval set never shares a dialogue with training.
- `pairs_full.jsonl`: the same pairs with all scores, for analysis.
- `spot_check.csv`: random pairs to read by hand. **Do this before training**: if more than about 1 in 5 looks wrong
  (the chosen reply does not target the mistake better), change the rules or the judge prompt and re-run from section 7."""),

(CODE, r"""train_ids, eval_ids = (set(e["dialogue_id"] for e in part)
                       for part in split_dialogues(train_examples, CONFIG["dpo_eval_frac"], seed=CONFIG["seed"]))


def trl_row(p):
    return {"prompt": build_messages(by_key[p["key"]], CONFIG["include_profile"]),
            "chosen": [{"role": "assistant", "content": p["chosen"]["text"]}],
            "rejected": [{"role": "assistant", "content": p["rejected"]["text"]}]}


tag = CONFIG.get("pairs_tag", "")   # earlier pair sets keep their own file names
for name, ids in [("train", train_ids), ("eval", eval_ids)]:
    rows = [trl_row(p) for p in final if p["dialogue_id"] in ids]
    with open(OUT / f"pairs_{name}{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    print(f"pairs_{name}{tag}.jsonl: {len(rows)} pairs")
with open(OUT / f"pairs_full{tag}.jsonl", "w") as f:
    f.writelines(json.dumps(p) + "\n" for p in final)

stats = pair_stats(final)
print(pd.Series(stats).to_string())
json.dump({"config": CONFIG, "stats": stats, "turns_dropped": dict(drop_reasons), "no_pair": dict(skip)},
          open(OUT / f"pair_report{tag}.json", "w"), indent=2, default=str)

rng = random.Random(CONFIG["seed"])
sample = rng.sample(final, min(CONFIG["spot_check_n"], len(final)))
pd.DataFrame([{"key": p["key"], "profile": by_key[p["key"]]["student_profile"],
               "student_last_message": by_key[p["key"]]["history"][-1]["text"],
               "chosen": p["chosen"]["text"], "rejected": p["rejected"]["text"],
               "chosen_T": p["chosen"]["scores"]["T"], "rejected_T": p["rejected"]["scores"]["T"],
               "pair_type": p["pair_type"], "chosen_really_better (y/n)": "", "notes": ""}
              for p in sample]).to_csv(OUT / f"spot_check{tag}.csv", index=False)
print(f"Saved {len(sample)} pairs to spot_check{tag}.csv")

log = pd.DataFrame(compute_log)
if not log.empty:
    hours = log["minutes"].sum() / 60
    price = CONFIG["gpu_price_per_hour"]
    print(log.to_string(index=False))
    print(f"Total: {hours:.2f} GPU hours on {GPU_NAME}" + (f" = ${hours * price:.2f}" if price else ""))"""),

(MD, r"""## Next: train DPO (separate notebook)

1. Load Qwen2.5-1.5B-Instruct, load the baseline LoRA and **merge** it (`merge_and_unload()`), so the merged
   baseline is both the starting point and the frozen reference model.
2. Train a **new** LoRA with TRL's `DPOTrainer` on `pairs_train.jsonl` (learning rate 5e-5, batch size 8, beta 0.1),
   with `pairs_eval.jsonl` as the eval set. Leave `ref_model=None` so TRL uses the merged baseline with the adapter
   switched off as the reference.
3. Watch `rewards/accuracies`, `rewards/margins`, and `logps/chosen`; read 20 generations before the full test run.
4. Generate on all 3,004 test turns with `build_messages(e, include_profile=True)` and greedy decoding, exactly like
   the other strategies, and score with every metric, including the evaluation judge (not the DPO judge)."""),
]


def to_source(text):
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def main():
    rules_src = (HERE / "pair_rules.py").read_text().rstrip("\n")
    cells = []
    for kind, src in CELLS:
        src = src.replace("__PAIR_RULES__", rules_src)
        cell = {"cell_type": kind, "metadata": {}, "source": to_source(src)}
        if kind == CODE:
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "build_dpo_pairs.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
