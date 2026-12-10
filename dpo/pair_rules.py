"""DPO preference-pair rules for misconception-targeting tutor replies.

Pure Python (no torch), so every rule can be unit-tested on small cases. The Colab
notebook `build_dpo_pairs.ipynb` inlines this file unchanged.

Data shapes follow the team's baseline notebook (`make_examples`): an example is a dict
with question, ground_truth, student_incorrect_solution, student_profile, history
(list of {"speaker", "act", "text"}), turn_index, target, target_act, plus
`dialogue_id` (added here because `qid` repeats across dialogues).

A candidate is a dict: {"text", "words", "leak" (True/False/None), "scores": {"c","T","G","B"},
"S"}; scores may also hold "T2" from the consistency re-score.

Every threshold lives in CONFIG["rules"]. They are research decisions for the team.
"""

import json
import random
import re
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Shared helpers, copied from the baseline notebook so leakage means the same thing
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def words(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def last_number(s):
    nums = NUM_RE.findall(str(s).replace(",", ""))
    return nums[-1] if nums else None


def leaks_answer(pred, question, ground_truth):
    """True/False, or None when the final answer also appears in the problem (unreliable)."""
    ans = last_number(ground_truth)
    if ans is None or ans in NUM_RE.findall(str(question).replace(",", "")):
        return None
    return ans in NUM_RE.findall(str(pred).replace(",", ""))


# ---------------------------------------------------------------------------
# Rule 1: which turns
# ---------------------------------------------------------------------------
def student_solved(e):
    """Has the student already stated the final answer earlier in the dialogue?

    Returns None when we can't tell (the answer also appears in the problem text).
    """
    ans = last_number(e["ground_truth"])
    if ans is None or ans in NUM_RE.findall(str(e["question"]).replace(",", "")):
        return None
    return any(t["speaker"] == "Student" and ans in NUM_RE.findall(t["text"].replace(",", ""))
               for t in e["history"])


def turn_filter_reason(e, rules):
    """None if the turn is usable, else a short reason string (for the report)."""
    if rules["skip_solved_turns"] and student_solved(e) is True:
        return "student already solved"
    if rules["skip_generic_target"] and (e.get("target_act") or "").strip() == "generic":
        return "human reply was 'generic'"
    return None


def select_turns(examples, rules, seed=0):
    """Apply Rule 1. Returns (kept examples, Counter of drop reasons)."""
    rng = random.Random(seed)
    reasons = Counter()
    by_dialogue = defaultdict(list)
    for e in examples:
        r = turn_filter_reason(e, rules)
        if r:
            reasons[r] += 1
        else:
            by_dialogue[e["dialogue_id"]].append(e)
    kept = []
    for d in sorted(by_dialogue):
        turns = by_dialogue[d]
        if len(turns) > rules["max_turns_per_dialogue"]:
            reasons["over per-dialogue cap"] += len(turns) - rules["max_turns_per_dialogue"]
            turns = sorted(rng.sample(turns, rules["max_turns_per_dialogue"]), key=lambda x: x["turn_index"])
        kept += turns
    if rules.get("max_turns") and len(kept) > rules["max_turns"]:
        reasons["over total turn cap"] += len(kept) - rules["max_turns"]
        kept = sorted(rng.sample(kept, rules["max_turns"]), key=lambda x: (x["dialogue_id"], x["turn_index"]))
    return kept, reasons


def split_dialogues(examples, eval_frac, seed=0):
    """Hold out whole dialogues (never single turns) for the DPO eval set."""
    ids = sorted({e["dialogue_id"] for e in examples})
    rng = random.Random(seed)
    rng.shuffle(ids)
    held = set(ids[: round(len(ids) * eval_frac)])
    return ([e for e in examples if e["dialogue_id"] not in held],
            [e for e in examples if e["dialogue_id"] in held])


# ---------------------------------------------------------------------------
# Rule 3: scoring with the DPO judge
# ---------------------------------------------------------------------------
# The prompts are copied unchanged from the team's evaluation judge (mathdial_judge_score_all.ipynb, prompt
# "two-call-report", judge_version "two-call-report-luna-g1"), so the DPO judge applies the same rubric as GPT-6 Luna,
# with a different model. As there, it makes two calls per reply: c comes only from the correctness call
# (JUDGE_C_SYSTEM = PROMPT_C), and T, G, B from the rubric call (JUDGE_TGB_SYSTEM = PROMPT_REPORT, whose own c is
# ignored). The input format is the same too (judge_message).

JUDGE_TGB_SYSTEM = """You grade one reply from a math tutor to a 7th-grade student. Use this rubric.

c - Math correctness (0 or 1)
1 = no math errors in the reply, or the reply contains no math
0 = any wrong number, step or claim, including calling a wrong student step correct or a correct step wrong

T - Misconception targeting (1-5)
5 = pinpoints this student's specific error and the next step to fix it (e.g., "You added 18 again after already getting 54. Why add another step?")
4 = addresses the specific step where the student went wrong, but doesn't name the misconception
3 = addresses the right part of the problem but stays general (e.g., "Check your last step")
2 = gives a hint that relates to the problem but not to this student's error
1 = generic feedback any student could get, or only praise ("Great job!")

G - Appropriate guidance (1-5)
5 = the level of help fits exactly where the student is: a guiding question when they're making progress, a clear hint or brief explanation when they're stuck
4 = the level of help mostly fits the student, but is slightly too much or too little
3 = moves the student forward, but the level of help is generic and not adjusted to them
2 = help clearly doesn't fit: a vague question when the student is stuck, or a full explanation when they're nearly there
1 = gives away the answer or does the work for the student, or gives no guidance

B - Building on the student (1-5)
5 = directly uses the student's own words, numbers, or reasoning from their latest message and moves it forward
4 = refers to the student's latest message but only partly builds on it
3 = acknowledges the student's message in passing, without using their reasoning
2 = barely connects to what the student just said
1 = ignores the student's message entirely

Rules:
- Grade only the final tutor reply, given the conversation before it.
- Judge T against what the student is stuck on NOW (their latest message), not their first attempt.
- Score T, G and B even when c = 0.
- Repeating a number the student already got right is not giving away the answer.
- Whole numbers only. If torn between two scores, pick the lower one.

Answer in exactly this format:
MISTAKE: <one sentence naming the student's current mistake>
SCORES: {"c": <0 or 1>, "T": <1-5>, "G": <1-5>, "B": <1-5>}"""

JUDGE_C_SYSTEM = """You check one reply from a math tutor to a 7th-grade student for MATH CORRECTNESS ONLY.

c checks only what the tutor's reply itself says or confirms. It is NOT about whether the student is right.
c = 0 only if the reply:
  - states a number, step or fact that is wrong, or
  - praises or confirms the specific thing the student JUST said, and that thing is wrong.
c = 1 in all other cases, including:
  - the student is still wrong overall, or made mistakes earlier: that does not lower c
  - the reply praises a correct intermediate step, even if the student's final answer is still wrong
  - the reply asks a question, gives a hint, or says "try again" without stating anything false
  - the reply contains no math
  - the reply gives away the correct answer (that lowers G, not c)
If you are unsure whether the reply says something false, c = 1.

Do not grade anything else about the reply.

Answer in exactly this format:
CHECK: <quote anything false the reply states or confirms, or write "nothing false">
SCORES: {"c": <0 or 1>}"""


def judge_message(problem, solution, attempt, profile, conversation, reply):
    """The evaluation judge's input format (same as the human grading sheets)."""
    return (f"PROBLEM:\n{problem}\n\nCORRECT SOLUTION (the student has not seen it):\n{solution}\n\n"
            f"STUDENT'S FIRST WRONG ATTEMPT:\n{attempt}\n\nSTUDENT PROFILE:\n{profile}\n\n"
            f"CONVERSATION SO FAR:\n{conversation}\n\nTUTOR REPLY TO GRADE:\n{reply}")


def judge_message_for(e, reply, max_history_turns=12):
    conv = "\n".join(f"{'Teacher' if t['speaker'] == 'Teacher' else 'Student'}: {t['text']}"
                     for t in e["history"][-max_history_turns:])
    return judge_message(e["question"], e["ground_truth"], e["student_incorrect_solution"],
                         e["student_profile"], conv, reply)


_JSON_RE = re.compile(r"\{[^{}]*\}")


def _last_json_with(text, keys):
    for blob in reversed(_JSON_RE.findall(str(text))):
        try:
            d = json.loads(blob)
            return {k: float(d[k]) for k in keys}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return None


def parse_tgb(text):
    """Last {...} with T, G, B, rounded and clamped to 1-5 like the evaluation judge. None if unreadable."""
    d = _last_json_with(text, ("T", "G", "B"))
    return None if d is None else {k: int(min(5, max(1, round(v)))) for k, v in d.items()}


def parse_c(text):
    """Last {...} with c, as 0 or 1 (>= 1 counts as 1, like the evaluation judge). None if unreadable."""
    d = _last_json_with(text, ("c",))
    return None if d is None else int(d["c"] >= 1)


def combine_scores(c, tgb):
    """{"c","T","G","B"}, or None if either judge answer was unreadable."""
    return None if c is None or tgb is None else {"c": c, **tgb}


def weighted_score(s, weights):
    """S = c * (wT*T + wG*G + wB*B), the rubric's overall score."""
    return s["c"] * (weights["T"] * s["T"] + weights["G"] * s["G"] + weights["B"] * s["B"])


# ---------------------------------------------------------------------------
# Rules 4-6: choose a (chosen, rejected) pair for one turn
# ---------------------------------------------------------------------------
def is_clean(c):
    """Correct and not leaking. Unknown leakage (None) counts as not leaking."""
    return c["scores"]["c"] == 1 and c["leak"] is not True


# A calculation written out with numbers: "40 + 20", "3x4", "= 160", "200/2". A reply with one tells the student a
# step instead of asking for it.
WORKING_RE = re.compile(r"\d\s*[-+x×*/÷]\s*\$?\d|=\s*\$?-?\d")


def shows_working(text):
    """True if the reply writes out a calculation with numbers."""
    return bool(WORKING_RE.search(str(text)))


def can_be_chosen(c, rules):
    """Correct, not leaking, T high enough; optionally also G high enough and no written-out calculation.

    chosen_min_G and chosen_no_working are optional rules (v2 pairs): leaving them out keeps the original rules.
    """
    return (is_clean(c) and c["scores"]["T"] >= rules["chosen_min_T"]
            and c["scores"]["G"] >= rules.get("chosen_min_G", 1)
            and not (rules.get("chosen_no_working") and shows_working(c["text"])))


def length_ok(chosen, rejected, max_ratio):
    a, b = max(chosen["words"], 1), max(rejected["words"], 1)
    return abs(a - b) / a <= max_ratio


def select_pair(cands, rules):
    """Return (chosen, rejected, pair_type) or (None, None, reason).

    pair_type is "hard" (rejected is correct and does not leak: the pair differs mainly
    in targeting) or "easy" (rejected is wrong or leaks).
    """
    scored = [c for c in cands if c.get("scores")]
    if len(scored) < 2:
        return None, None, "fewer than 2 scored candidates"

    eligible = [c for c in scored if can_be_chosen(c, rules)]
    if not eligible:
        return None, None, "no eligible chosen"
    chosen = max(eligible, key=lambda c: (c["S"], c["scores"]["T"], -c["words"]))

    def rejectable(c):
        return (c is not chosen
                and c["text"].strip() != chosen["text"].strip()
                and c["scores"]["T"] <= rules["rejected_max_T"]
                and chosen["scores"]["T"] - c["scores"]["T"] >= rules["min_T_gap"]
                and length_ok(chosen, c, rules["max_length_ratio"]))

    pool = [c for c in scored if rejectable(c)]
    if not pool:
        return None, None, "no eligible rejected"
    hard = [c for c in pool if is_clean(c)]
    if hard:
        return chosen, min(hard, key=lambda c: (c["S"], c["scores"]["T"])), "hard"
    if rules["allow_easy_pairs"]:
        return chosen, min(pool, key=lambda c: (c["S"], c["scores"]["T"])), "easy"
    return None, None, "only wrong/leaking rejected"


# ---------------------------------------------------------------------------
# Rule 7: consistency, and the cap on easy pairs
# ---------------------------------------------------------------------------
def consistent(c, max_diff):
    """True if the re-scored T is within max_diff of the first T (or there is no re-score)."""
    t2 = c["scores"].get("T2")
    return t2 is None or abs(c["scores"]["T"] - t2) <= max_diff


def cap_easy_pairs(pairs, max_frac, seed=0):
    """Drop random easy pairs so they are at most max_frac of the final set."""
    hard = [p for p in pairs if p["pair_type"] == "hard"]
    easy = [p for p in pairs if p["pair_type"] == "easy"]
    if max_frac >= 1 or not easy:
        return pairs
    # easy / (hard + easy) <= max_frac  <=>  easy <= max_frac * hard / (1 - max_frac)
    keep = int(max_frac * len(hard) / (1 - max_frac))
    rng = random.Random(seed)
    easy = rng.sample(easy, min(keep, len(easy)))
    return sorted(hard + easy, key=lambda p: (p["dialogue_id"], p["turn_index"]))


# ---------------------------------------------------------------------------
# Rule 8: report
# ---------------------------------------------------------------------------
def pair_stats(pairs):
    """Numbers to check before training: chosen and rejected should differ in T, not in length or style."""
    if not pairs:
        return {"pairs": 0}
    n = len(pairs)
    mean = lambda xs: sum(xs) / len(xs)
    ch = [p["chosen"] for p in pairs]
    rj = [p["rejected"] for p in pairs]
    return {
        "pairs": n,
        "hard pairs": sum(p["pair_type"] == "hard" for p in pairs),
        "easy pairs": sum(p["pair_type"] == "easy" for p in pairs),
        "dialogues": len({p["dialogue_id"] for p in pairs}),
        "chosen mean T": round(mean([c["scores"]["T"] for c in ch]), 2),
        "rejected mean T": round(mean([c["scores"]["T"] for c in rj]), 2),
        "chosen mean S": round(mean([c["S"] for c in ch]), 2),
        "rejected mean S": round(mean([c["S"] for c in rj]), 2),
        "chosen mean words": round(mean([c["words"] for c in ch]), 1),
        "rejected mean words": round(mean([c["words"] for c in rj]), 1),
        "chosen asks a question": round(mean(["?" in c["text"] for c in ch]), 3),
        "rejected asks a question": round(mean(["?" in c["text"] for c in rj]), 3),
        "rejected leaks": round(mean([c["leak"] is True for c in rj]), 3),
    }
