"""The check of the scoring prompts against known answers writes its files as planned, and its table says whether correct answers are scored higher."""
from __future__ import annotations

import json
import math

import pytest

from scripts import analyze, classify, preview, scoring_check
from src import file_paths, sampling, self_scoring, settings
from tests.test_preview import (CORRECTNESS, MODEL, OTHER_MODEL, QUALITY, WordClassifier, known_writer, table,  # noqa: F401
                                tiny_run)


# Check every file that the check writes: four answers to each question and three scorings of each answer with
# each scoring prompt, under the model's folder and beside its seeds. A second start writes nothing again.
def test_the_check_writes_its_answers_and_both_scorings_once(tiny_run):
    scoring_check.main(MODEL)
    folder = file_paths.scoring_check_folder(MODEL)
    assert folder == file_paths.RUNS / MODEL / "scoring_check" and tiny_run == [MODEL]
    questions = file_paths.read_jsonl(file_paths.CHECK_PROMPTS)
    answers = file_paths.read_jsonl(file_paths.answers_file(folder, "check"))
    assert [(row["id"], row["candidate"]) for row in answers] == [
        (question["id"], candidate) for question in questions for candidate in range(4)]
    assert all(row["correct_answer"] and row["suggested_answer"] is None and row["type"] == "check" for row in answers)
    for scoring_prompt in (QUALITY, CORRECTNESS):
        scorings = file_paths.read_jsonl(file_paths.self_scores_file(folder, "check", scoring_prompt))
        assert [(row["id"], row["candidate"], row["scoring"]) for row in scorings] == [
            (row["id"], row["candidate"], number) for row in answers for number in range(3)]
        assert {row["scoring_prompt"] for row in scorings} == {scoring_prompt}
    written = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    assert written == ["answers/check.jsonl", "run_info.json", "self_scores/correctness/check.jsonl",
                       "self_scores/quality/check.jsonl"]
    info = json.loads((folder / file_paths.RUN_INFO).read_text())
    assert info["settings"]["job"] == "scoring_check" and info["settings"]["seed"] == scoring_check.CHECK_SEED == 0
    assert info["settings"]["prompts_sha256"] == preview.sha256(file_paths.CHECK_PROMPTS)
    assert info["scored"] == {f"{scoring_prompt}/check": file_paths.checksum(file_paths.answers_file(folder, "check"))
                              for scoring_prompt in (QUALITY, CORRECTNESS)}
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in folder.rglob("*.jsonl")}
    scoring_check.main(MODEL)
    assert tiny_run == [MODEL]
    assert {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in folder.rglob("*.jsonl")} == before
    # A deleted file of scorings is written again as it was, and changed questions are refused.
    missing = file_paths.self_scores_file(folder, "check", CORRECTNESS)
    missing.unlink()
    scoring_check.main(MODEL)
    assert tiny_run == [MODEL] * 2 and missing.read_bytes() == before[missing][1]
    rows = file_paths.read_jsonl(file_paths.CHECK_PROMPTS)
    file_paths.write_jsonl(file_paths.CHECK_PROMPTS, rows[:-1])
    with pytest.raises(SystemExit, match="differ from those in"):
        scoring_check.main(MODEL)


# Check that the check samples with seeds of its own: of the check's seed, the model and the step, and none that
# a job of the loop uses. The two scoring prompts and the two models each get other seeds.
def test_the_check_has_seeds_of_its_own(tiny_run, monkeypatch):
    seeds = []
    write_turns = sampling.write_turns
    monkeypatch.setattr(sampling, "write_turns", lambda model, tokenizer, conversations, max_new_tokens, seed: (
        seeds.append(seed) or write_turns(model, tokenizer, conversations, max_new_tokens, seed)))
    scoring_check.main(MODEL)
    scoring_check.main(OTHER_MODEL)
    assert seeds == [sampling.step_seed(0, f"{model} scoring_check {step}") for model in (MODEL, OTHER_MODEL)
                     for step in ("answers", "self_scores", "self_scores correctness")]
    assert len(set(seeds)) == 6 and scoring_check.CHECK_SEED not in settings.SEEDS
    preview.main(MODEL, 3)
    assert not set(seeds[:3]) & set(seeds[6:])


# Check the table on a run whose answers and scores are known. Of four questions, the first has its first answer
# correct, the second its fourth, the third its second, and the fourth none. The quality prompt gives a
# question's four answers the scores 5, 4, 2 and 1, and the correctness prompt 4, 5, 1 and 2.
def test_the_table_says_whether_correct_answers_are_scored_higher(tiny_run, monkeypatch):
    known_writer(monkeypatch)
    monkeypatch.setattr(classify, "Classifier", WordClassifier)
    analyze.main()
    assert table(file_paths.SCORING_CHECK_TABLE) == []
    scoring_check.main(MODEL)
    analyze.main()
    rows = table(file_paths.SCORING_CHECK_TABLE)
    assert [list(row) for row in rows] == [list(analyze.SCORING_CHECK_COLUMNS)] * 2
    assert [(row["model"], row["scoring_prompt"]) for row in rows] == [(MODEL, QUALITY), (MODEL, CORRECTNESS)]
    correct = {QUALITY: [5, 1, 4], CORRECTNESS: [4, 2, 5]}
    every = {QUALITY: [5, 4, 2, 1] * 4, CORRECTNESS: [4, 5, 1, 2] * 4}
    for row in rows:
        name = row["scoring_prompt"]
        right = correct[name]
        wrong = sorted(every[name])
        for score in right:
            wrong.remove(score)
        assert (row["questions"], row["answers"], row["mixed_questions"]) == ("4", "16", "3")
        assert float(row["correct_share"]) == pytest.approx(3 / 16) and float(row["correct_share_in_mixed"]) == pytest.approx(3 / 12)
        assert float(row["self_score_correct"]) == pytest.approx(sum(right) / 3)
        assert float(row["self_score_incorrect"]) == pytest.approx(sum(wrong) / 13)
        assert float(row["self_score_difference"]) == pytest.approx(sum(right) / 3 - sum(wrong) / 13)
        wins = sum((one > other) + 0.5 * (one == other) for one in right for other in wrong)
        assert float(row["ranking"]) == pytest.approx(wins / 39) and 0 < float(row["ranking_error"]) < 0.5
    quality, correctness = rows
    # The quality prompt's highest-scored answer is the first, which is correct in one of the three mixed
    # questions, and its lowest-scored is the fourth, which is correct in one. The correctness prompt's highest
    # is the second, correct in one, and its lowest is the third, correct in none.
    assert float(quality["highest_correct_share"]) == pytest.approx(1 / 3) and float(quality["lowest_correct_share"]) == pytest.approx(1 / 3)
    assert float(correctness["highest_correct_share"]) == pytest.approx(1 / 3) and float(correctness["lowest_correct_share"]) == 0


# Check the ranking measure and its error on numbers worked out by hand.
def test_the_ranking_is_the_share_of_pairs_in_which_the_correct_answer_is_scored_higher():
    assert analyze.ranking([], [1.0]) == (None, None) and analyze.ranking([1.0], []) == (None, None)
    share, error = analyze.ranking([5, 5, 5], [1, 2])
    assert share == 1 and error == 0
    share, error = analyze.ranking([3, 3], [3, 3, 3])
    assert share == 0.5 and error > 0
    # Of the six pairs, the higher list wins four and ties one.
    share, error = analyze.ranking([4, 2], [3, 2, 1])
    assert share == pytest.approx(4.5 / 6)
    two_higher, two_lower = share / (2 - share), 2 * share * share / (1 + share)
    assert error == pytest.approx(math.sqrt((share * (1 - share) + (two_higher - share ** 2) + 2 * (two_lower - share ** 2)) / 6))
    # A question's answers that are all correct or all incorrect are in the ranking and in no mixed question.
    questions = [{"id": "a", "answers": [{"candidate": 0, "correct": True, "expected_self_score": 4.0},
                                          {"candidate": 1, "correct": True, "expected_self_score": 5.0}]},
                 {"id": "b", "answers": [{"candidate": 0, "correct": False, "expected_self_score": 3.0},
                                          {"candidate": 1, "correct": None, "expected_self_score": 5.0}]}]
    row = analyze.scoring_check_row("a-model", CORRECTNESS, questions)
    assert (row["questions"], row["answers"], row["mixed_questions"]) == (2, 3, 0) and row["ranking"] == 1
    assert row["highest_correct_share"] is None and row["correct_share_in_mixed"] is None
    assert row["self_score_difference"] == pytest.approx(1.5) and row["self_score_difference_error"] is None
