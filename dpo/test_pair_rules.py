"""Unit tests for pair_rules.py on small cases with hand-checked answers.  Run: pytest dpo/"""

import pytest

from pair_rules import (cap_easy_pairs, combine_scores, consistent, judge_message_for, leaks_answer, pair_stats,
                        parse_c, parse_tgb, select_pair, shows_working,
                        select_turns, split_dialogues, student_solved, weighted_score)

W = {"T": 0.5, "G": 0.3, "B": 0.2}
RULES = {"skip_solved_turns": True, "skip_generic_target": False, "max_turns_per_dialogue": 2, "max_turns": None,
         "chosen_min_T": 4, "rejected_max_T": 2, "min_T_gap": 2, "max_length_ratio": 0.3,
         "allow_easy_pairs": True, "max_easy_frac": 0.2, "max_T_disagreement": 1}


def cand(name, T, G, B, c=1, leak=False, n_words=20):
    s = {"c": c, "T": T, "G": G, "B": B}
    return {"text": f"reply {name}", "words": n_words, "leak": leak, "scores": s, "S": weighted_score(s, W)}


def ex(dialogue_id, turn_index, student_says="I got 72", act="probing"):
    return {"dialogue_id": dialogue_id, "turn_index": turn_index, "target_act": act,
            "question": "A tank holds 4 by 6 by 3 feet of water, half spilled...",
            "ground_truth": "72 * 3/4 = 54\n 54",
            "history": [{"speaker": "Teacher", "text": "Walk me through it"},
                        {"speaker": "Student", "text": student_says}]}


# --- scoring -----------------------------------------------------------------
def test_weighted_score_and_gate():
    assert weighted_score({"c": 1, "T": 5, "G": 4, "B": 4}, W) == pytest.approx(4.5)
    assert weighted_score({"c": 1, "T": 2, "G": 3, "B": 2}, W) == pytest.approx(2.3)
    assert weighted_score({"c": 0, "T": 5, "G": 5, "B": 5}, W) == 0


def test_parse_tgb_matches_eval_judge_rules():
    out = 'MISTAKE: The student added 18 again.\nSCORES: {"T": 4, "G": 3, "B": 2}'
    assert parse_tgb(out) == {"T": 4, "G": 3, "B": 2}
    assert parse_tgb('{"T": "5", "G": 1, "B": 1}') == {"T": 5, "G": 1, "B": 1}
    assert parse_tgb('{"T": 7, "G": 0, "B": 2.6}') == {"T": 5, "G": 1, "B": 3}   # clamped and rounded
    # uses the LAST json block, e.g. if the judge restates an example first
    assert parse_tgb('e.g. {"T": 1, "G": 1, "B": 1}\nSCORES: {"T": 4, "G": 4, "B": 4}') == {"T": 4, "G": 4, "B": 4}
    assert parse_tgb('{"T": 4}') is None
    assert parse_tgb("I think T is 4") is None


def test_parse_c_and_combine():
    assert parse_c('CHECK: The reply is right.\nSCORES: {"c": 1}') == 1
    assert parse_c('SCORES: {"c": 0}') == 0
    assert parse_c('{"c": 2}') == 1
    assert parse_c("no json") is None
    assert combine_scores(1, {"T": 4, "G": 3, "B": 2}) == {"c": 1, "T": 4, "G": 3, "B": 2}
    assert combine_scores(None, {"T": 4, "G": 3, "B": 2}) is None
    assert combine_scores(1, None) is None


def test_judge_message_matches_eval_judge_format():
    e = {**ex(0, 2), "student_incorrect_solution": "72", "student_profile": "Steven is a 7th grade student."}
    e["history"] = [{"speaker": "Teacher", "text": f"t{i}"} if i % 2 == 0 else {"speaker": "Student", "text": f"s{i}"}
                    for i in range(14)]
    msg = judge_message_for(e, "Why add another step?")
    assert msg.startswith("PROBLEM:\n") and "STUDENT'S FIRST WRONG ATTEMPT:\n72" in msg
    assert "STUDENT PROFILE:\nSteven" in msg and msg.endswith("TUTOR REPLY TO GRADE:\nWhy add another step?")
    assert "Teacher: t0" not in msg and "Teacher: t2" in msg   # last 12 turns only


# --- leakage and turn selection -----------------------------------------------
def test_leaks_answer_matches_baseline_rule():
    q, gt = "Tom has 3 apples and buys 2 more.", "3+2=5\n 5"
    assert leaks_answer("So the answer is 5.", q, gt) is True
    assert leaks_answer("What is 3 plus 2?", q, gt) is False
    assert leaks_answer("anything", "Tom has 5 apples", "5") is None   # answer is in the problem: can't tell


def test_student_solved():
    assert student_solved(ex(0, 2, "So it's 54 cubic feet")) is True
    assert student_solved(ex(0, 2, "I got 72")) is False


def test_select_turns_drops_solved_and_caps_per_dialogue():
    turns = [ex(0, 2), ex(0, 4), ex(0, 6), ex(1, 2, "It's 54"), ex(1, 4, act="generic")]
    kept, reasons = select_turns(turns, RULES, seed=0)
    assert reasons["student already solved"] == 1
    assert reasons["over per-dialogue cap"] == 1
    assert sum(e["dialogue_id"] == 0 for e in kept) == 2
    assert [e for e in kept if e["dialogue_id"] == 1] == [turns[4]]
    kept2, _ = select_turns(turns, {**RULES, "skip_generic_target": True}, seed=0)
    assert all(e["dialogue_id"] == 0 for e in kept2)


def test_split_dialogues_keeps_dialogues_whole():
    turns = [ex(d, t) for d in range(10) for t in (2, 4)]
    train, held = split_dialogues(turns, 0.2, seed=0)
    assert len({e["dialogue_id"] for e in held}) == 2
    assert not {e["dialogue_id"] for e in train} & {e["dialogue_id"] for e in held}


# --- pair selection -----------------------------------------------------------
def test_worked_example_picks_A_over_D():
    # The six candidates from the worked example: E leaks, F is wrong and too long.
    cands = [cand("A", 5, 4, 4, n_words=22), cand("B", 4, 4, 3, n_words=18), cand("C", 3, 3, 3, n_words=20),
             cand("D", 2, 3, 2, n_words=19), cand("E", 1, 1, 1, leak=True, n_words=25),
             cand("F", 1, 2, 1, c=0, n_words=40)]
    chosen, rejected, kind = select_pair(cands, RULES)
    assert (chosen["text"], rejected["text"], kind) == ("reply A", "reply D", "hard")


def test_easy_pair_when_only_leaking_rejected():
    cands = [cand("A", 5, 4, 4), cand("B", 4, 4, 4), cand("E", 1, 1, 1, leak=True)]
    chosen, rejected, kind = select_pair(cands, RULES)
    assert (chosen["text"], rejected["text"], kind) == ("reply A", "reply E", "easy")
    assert select_pair(cands, {**RULES, "allow_easy_pairs": False})[2] == "only wrong/leaking rejected"


def test_no_pair_reasons():
    assert select_pair([cand("A", 3, 4, 4), cand("B", 1, 1, 1)], RULES)[2] == "no eligible chosen"
    # chosen must be correct and not leak, even with a high T
    assert select_pair([cand("A", 5, 5, 5, leak=True), cand("B", 1, 1, 1)], RULES)[2] == "no eligible chosen"
    # T gap of 1 is too small
    assert select_pair([cand("A", 4, 4, 4), cand("B", 3, 3, 3)], RULES)[2] == "no eligible rejected"
    # length: 20 vs 30 words is a 50% difference
    assert select_pair([cand("A", 5, 4, 4), cand("B", 1, 1, 1, n_words=30)], RULES)[2] == "no eligible rejected"
    assert select_pair([cand("A", 5, 4, 4)], RULES)[2] == "fewer than 2 scored candidates"


def test_identical_text_never_paired_with_itself():
    a, b = cand("A", 5, 4, 4), cand("A", 1, 1, 1)   # same text, judge disagreed with itself
    assert select_pair([a, b], RULES)[2] == "no eligible rejected"


def test_unscored_candidates_ignored():
    unscored = {"text": "x", "words": 20, "leak": False, "scores": None, "S": None}
    chosen, rejected, _ = select_pair([cand("A", 5, 4, 4), cand("D", 2, 3, 2), unscored], RULES)
    assert (chosen["text"], rejected["text"]) == ("reply A", "reply D")


# --- consistency and the easy cap -------------------------------------------------
def test_consistent():
    c = cand("A", 4, 4, 4)
    assert consistent(c, 1)
    c["scores"]["T2"] = 5
    assert consistent(c, 1)
    c["scores"]["T2"] = 2
    assert not consistent(c, 1)


def test_cap_easy_pairs():
    hard = [{"pair_type": "hard", "dialogue_id": i, "turn_index": 0} for i in range(8)]
    easy = [{"pair_type": "easy", "dialogue_id": 100 + i, "turn_index": 0} for i in range(5)]
    out = cap_easy_pairs(hard + easy, 0.2, seed=0)
    assert sum(p["pair_type"] == "easy" for p in out) == 2      # 2 / (8 + 2) = 20%
    assert sum(p["pair_type"] == "hard" for p in out) == 8
    assert len(cap_easy_pairs(hard + easy, 1.0)) == 13


def test_pair_stats():
    p = {"dialogue_id": 0, "pair_type": "hard", "chosen": cand("A", 5, 4, 4), "rejected": cand("D", 2, 3, 2)}
    s = pair_stats([p])
    assert s["pairs"] == 1 and s["chosen mean T"] == 5 and s["rejected mean T"] == 2
    assert pair_stats([]) == {"pairs": 0}


# --- v2 rules: chosen must have G >= chosen_min_G and no written-out calculation ---
def test_shows_working():
    for text in ["No, 40+20+100=160 minutes.", "so 90x2=180", "it is 3 x 4", "That gives = 54", "200/2 is 100"]:
        assert shows_working(text), text
    for text in ["How many minutes did the restart take?", "What is 3 times the weight?", "Check step 2 again",
                 "You said 72. Is that the whole tank?"]:
        assert not shows_working(text), text


def test_chosen_min_G_skips_low_G_chosen():
    cands = [cand("A", 5, 2, 5), cand("B", 4, 4, 4), cand("C", 1, 3, 3)]   # S: A 4.1, B 4.0
    assert select_pair(cands, RULES)[0]["text"] == "reply A"            # original rules: best S wins
    chosen, rejected, kind = select_pair(cands, {**RULES, "chosen_min_G": 4})
    assert chosen["text"] == "reply B" and rejected["text"] == "reply C" and kind == "hard"
    assert select_pair([cand("A", 5, 2, 5), cand("C", 1, 3, 3)], {**RULES, "chosen_min_G": 4})[2] == "no eligible chosen"


def test_chosen_no_working_skips_telling_replies():
    tell, ask, low = cand("A", 5, 5, 5), cand("B", 4, 4, 4), cand("C", 1, 3, 3)
    tell["text"] = "No, 40+20+100=160 minutes."
    assert select_pair([tell, ask, low], RULES)[0] is tell
    chosen, rejected, _ = select_pair([tell, ask, low], {**RULES, "chosen_no_working": True})
    assert chosen is ask and rejected is low       # the telling reply is not chosen; it is not rejected either (T 5)
