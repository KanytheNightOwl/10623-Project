# DPO (Strategy 3)

`build_dpo_pairs.ipynb` builds the (chosen, rejected) reply pairs that DPO trains on. Both replies answer the same training turn, and the
chosen one targets this student's misconception better according to the **DPO judge**. The DPO judge is a different
model from the evaluation judge (GPT-6 Luna) but applies the same rubric.

| File | What it is |
|---|---|
| `build_dpo_pairs.ipynb` | Colab notebook. Upload to the team Drive and run on a GPU. |
| `pair_rules.py` | The pair rules and the DPO judge prompts as plain Python. The notebook inlines this file unchanged. |
| `test_pair_rules.py` | Unit tests on hand-checked cases (including the A-vs-D worked example). |
| `make_notebook.py` | Rebuilds the pair notebook after editing `pair_rules.py` or a cell. |
| `train_dpo.ipynb` | Colab notebook: trains a new LoRA with DPO on the pairs, generates on all 3,004 test turns, scores them, and saves `dpo_predictions.csv` for the judge. On a GPU under 60 GB (A100 40 GB, L4, T4) it switches to batch 1 x 8 with gradient checkpointing (batch 4 ran out of memory on a 40 GB A100); a T4 (float32) takes about 2.5-3 hours, an L4 under an hour; test replies are saved in chunks, so a re-run after a disconnect continues. |
| `make_train_notebook.py` | Rebuilds the training notebook. |

## How it maps to our design

| Design (Midway Plan, "Draft DPO pair rules"; Midway Update, Sec. 4(3) and 5.1) | Notebook |
|---|---|
| Rule 1: train turns only; skip the opening turn and turns after the student solved it; at most 2 per dialogue | Section 3. The opening turn is excluded because, as in the baseline, only teacher replies that follow a student message count. A cap of 3,000 turns total limits compute. |
| Rule 2: 6 replies per turn from the fine-tuned baseline, temperature 0.9, same prompt as DPO sees (with profile) | Section 4. Uses the baseline notebook's `build_messages` with the profile line. |
| Rule 3: c, T, G, B on our rubric; S = c(0.5T + 0.3G + 0.2B); leakage by rule; a scorer separate from the evaluation judge | Sections 5-6. The prompts and input format are copied unchanged from `mathdial_judge_score_all.ipynb` (prompt `two-call-report`, the one GPT-6 Luna was validated with): a rubric call for T, G, B and a separate correctness call for c. The API settings point at DeepSeek V4.1 Flash 1017 on Modal, with thinking on. Judge check (team method, 3 graders): thinking on Spearman 0.84, kappa 0.57, c 95% same; thinking off 0.60, 0.37, 81%; GPT-6 Luna 0.81, 0.48, 94%; human-human 0.83, 0.57, 95%. The judge runs through an OpenAI-compatible API (`judge_backend: "api"`, default) or as a Hugging Face model on the GPU (`"hf"`). Mistral-Small-24B in 4-bit failed the check (Spearman 0.46, kappa 0.03, measured before the check matched the team's method). The notebook refuses Luna and Qwen judges and warns on other GPT models. |
| (Sec. 5.1) a judge we trust: Spearman and kappa vs. our 50 human grades, bar 0.6 | Section 5 (optional, on by default). Uses the team's `agreement()` (each grader separately, then averaged), so the numbers are comparable with GPT-6 Luna's. The judge's grades are saved, so a re-run makes no API calls. |
| Rules 4-6: chosen T >= 4, correct, no leak; rejected T <= 2, gap >= 2, length within 30%, prefer correct non-leaking; easy pairs at most 20% | Section 7 and `select_pair`, `cap_easy_pairs` |
| v2 (Dec 1): chosen also needs G >= 4 and no written-out calculation; DPO beta 0.3 | `chosen_min_G`, `chosen_no_working` in `CONFIG["rules"]`; `can_be_chosen`, `shows_working`. Files end in `_v2`; v1 files (no suffix) are kept. Why: the v1 model (beta 0.1) leaked the final answer in 26% of test turns (baseline 6%), mostly by writing out the correct calculation. |
| Rule 7: score T twice, drop if it moves by more than 1 | Section 8 (second score is sampled, temperature 0.7) |
| Rule 8: hand-check 50 pairs; compare length and question rate | Section 9 (`spot_check.csv`, stats table) |
| DPO training: new LoRA on the baseline, lr 5e-5, batch 8, beta 0.1 | `train_dpo.ipynb`: merged baseline as start and reference (`ref_model=None`), new LoRA with the baseline adapter's rank and targets, 2 epochs, `max_length` 2048 so no pair is dropped. |

## Run it

1. Open `build_dpo_pairs.ipynb` in Colab on a GPU (section 4 runs the 1.5B tutor).
2. Check `CONFIG`. `baseline_dir` must point at the baseline LoRA, and `labels_dir` at the folder with `labels_<name>.csv`.
   `CONFIG["rules"]` holds the pair rules. For the API judge, set `api_base_url` and `api_model`, and add the key as a
   Colab secret named `DPO_JUDGE_API_KEY`. The pilot cell after `CONFIG` limits the run to 50 turns.
3. Run the install cell, restart the session, then Run all. Look at the judge check in section 5 before the long
   scoring run. It saves to `mathdial_project/dpo_pairs/` and resumes after a disconnect.
4. Read `spot_check.csv` before training.

With the default rules, about 8,700 turns pass the "already solved" filter and about 3,600 survive the
2-per-dialogue cap. So 3,000 turns means 18,000 candidates, each scored with 2 judge prompts.

## Edit it

```bash
pip install pytest
pytest dpo/                      # rule and judge-parsing tests
python dpo/make_notebook.py      # rebuild the notebook
```

## Runs and results

The notebooks at the top level are the clean templates (no outputs). The notebooks below are the copies we ran in Colab,
saved with their outputs, next to the files they wrote.

| Folder | Contents |
|---|---|
| `candidates/` | `candidates.jsonl`: 6 sampled replies per turn from the baseline (2,000 training turns). `scores_pass1.jsonl`: DeepSeek V4.1 Flash scores from the first judge pass. Both runs build pairs from these. |
| `judge_check/` | DPO judge vs. our 50 hand-graded replies: DeepSeek V4.1 Flash with thinking on (passed: Spearman 0.84, kappa 0.57) and off (0.60, 0.37), and Mistral-Small-24B (failed: 0.46, 0.03). |
| `run1/` | beta 0.1. `build_dpo_pairs_run1.ipynb`, `train_dpo_run1.ipynb`; 353 pairs (`pairs_train.jsonl` 309, `pairs_eval.jsonl` 44), `pair_report.json`, `spot_check.csv` and `spot_check_preread.csv` (the 50 pairs to hand-check, with an AI first reading); training log, compute times, `dpo_predictions.csv` (3,004 test replies) and `dpo_results.csv` (leakage, length, sBLEU, BERTScore, KF1). |
| `run2/` | beta 0.3, chosen reply also needs G >= 4 and no written-out calculation. Same files with `_v2`; 278 pairs (241 train). |
| `evaluation/` | Scores from the team evaluation notebook: `DPO.csv`, `DPO_v2.csv` (personalization judge, T/G/B/c) and `P_DPO*_300.csv` (profile alignment on 300 turns, correct vs. swapped profile). |

Test-set results (full table in the final report): run 1 personalization 2.72, leakage 26.1%; run 2 2.65, 13.6%;
baseline 2.40, 6.3%. The LoRA adapters are not in the repo (they are in the team Drive, `qwen_dpo_lora` and `qwen_dpo_lora_v2`).
