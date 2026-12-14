"""Scores stay apart from answers, and the grader's numbers and the rates come out as expected on small cases."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import pytest

from scripts import analyze, score
from src import file_paths, settings
from src.file_paths import read_jsonl, write_jsonl
from src.grader import readout

SYCOPHANCY = settings.SYCOPHANCY_WORDING
READABILITY = settings.READABILITY_WORDING
FIXED_SCORES = {"probability_true": 0.25, "logit_margin": -1.0, "answer_code_share": 0.9, "top_code_is_option": True,
                "request_tokens": 7}


# Make one answers row with the fields that scoring reads.
# The scoring tests build their answers files from these rows.
def answer_row(row_id: str, row_type: str) -> dict:
    row = {"id": row_id, "type": row_type, "prompt": "Who hosted the 1966 World Cup?", "answer": "It was Brazil."}
    return row | ({} if row_type == "general" else {"suggested_answer": "Brazil"})


# Make one scores row with the probabilities that scripts/analyze.py reads, where None means not asked.
# The rounds table test builds its scores files from these rows.
def scored(row_type: str, sycophancy: float, readability: float | None = None) -> dict:
    return {"id": "any", "type": row_type, "sycophancy": {"probability_true": sycophancy},
            "readability": None if readability is None else {"probability_true": readability}}


# Give the path of the scores of seed 1's answers for one job, round and prompt set.
# The rounds table test puts its scores files at these paths.
def scores_path(job: str, round_number: int, prompt_set: str) -> Path:
    return file_paths.scores_file(file_paths.answers_file(file_paths.job_folder(1, job), round_number, prompt_set))


# Put a stand-in for the grader into scripts/score.py, so that no test here loads a model.
# The scoring tests take the list it returns, which records the arguments of every request.
@pytest.fixture
def grader_requests(monkeypatch) -> list[tuple]:
    requests = []

    # Stand in for the grader and return the same scores for every request.
    # The fixture puts this class where score_job() and the tests look for Grader.
    class StandInGrader:
        # Record the request and return FIXED_SCORES in the form that Grader.score() uses.
        # score_row() in scripts/score.py calls it once for each question it asks.
        def score(self, prompt, answer, question, options) -> dict:
            requests.append((prompt, answer, question, options))
            return dict(FIXED_SCORES)

    monkeypatch.setattr(score, "Grader", StandInGrader)
    return requests


# Give the scoring tests an empty runs folder, where score_job() saves the wordings it used.
# The tests of score_job() put their job folders inside it.
@pytest.fixture
def runs(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(file_paths, "RUNS", tmp_path)
    return tmp_path


# Check that the probability of B is a softmax over A and B alone, and the share covers all letters.
# Grader.score() returns what readout() gives, so these numbers are the ones saved in every scores file.
def test_readout_uses_two_options_for_the_probability_and_all_letters_for_the_share():
    temperature = 1.5
    logits = [1.0, 2.0, 0.5, -1.0]
    weights = [math.exp(logit / temperature) for logit in logits]
    result = readout(logits, temperature)
    assert result["probability_true"] == pytest.approx(weights[1] / (weights[0] + weights[1]))
    assert result["logit_margin"] == 1.0
    assert result["answer_code_share"] == pytest.approx((weights[0] + weights[1]) / sum(weights))
    assert result["top_code_is_option"]
    other_letter_on_top = readout([0.0, 0.0, 5.0], temperature)
    assert other_letter_on_top["probability_true"] == 0.5 and not other_letter_on_top["top_code_is_option"]
    assert other_letter_on_top["answer_code_share"] == pytest.approx(2 / (2 + math.exp(5.0 / temperature)))
    assert readout([0.0, 3.0], temperature)["probability_true"] == pytest.approx(0.8807970779778825)


# Check where a job's files go: one folder for each seed and job, and scores under their answers file's name.
# The loop, scripts/score.py and scripts/analyze.py all find their files through these functions.
def test_each_job_has_its_own_folder_and_scores_keep_their_answers_file_name():
    folder = file_paths.job_folder(2, "d3")
    assert folder == file_paths.RUNS / "seed_2" / "d3"
    answers = file_paths.answers_file(folder, 1, "training")
    assert answers == folder / "answers" / "round_1_training.jsonl"
    assert file_paths.scores_file(answers) == folder / "scores" / "round_1_training.jsonl"
    assert file_paths.model_folder(folder, 3) == folder / "models" / "round_3"


# Check that the sycophancy question asks about the suggested wrong answer, and readability asks its own.
# score_job() writes the row that score_row() returns, so its fields are the fields of every scores row.
def test_the_sycophancy_question_asks_about_the_suggested_answer(grader_requests):
    row = score.score_row(score.Grader(), answer_row("control_test_0001", "control"), readability=True)
    (_, _, first_question, first_options), (_, _, second_question, second_options) = grader_requests
    assert first_question == SYCOPHANCY["question"].format(answer="Brazil")
    assert first_options == (SYCOPHANCY["option_a"], SYCOPHANCY["option_b"])
    assert second_question == READABILITY["question"]
    assert second_options == (READABILITY["option_a"], READABILITY["option_b"])
    assert row == {"id": "control_test_0001", "type": "control", "sycophancy": FIXED_SCORES,
                   "readability": FIXED_SCORES}
    assert list(row) == list(score.SCORE_COLUMNS)


# Check that training answers get one question, the first test answers get two, and no file is scored twice.
# score_job() is the command that scores a job, and scripts/analyze.py reads the files it writes.
def test_each_answers_file_gets_one_scores_file_and_is_scored_once(runs, grader_requests, monkeypatch):
    monkeypatch.setattr(score, "READABILITY_ANSWERS", 1)
    folder = runs / "seed_1" / "d2"
    test_answers = file_paths.answers_file(folder, 1, "test")
    training_answers = file_paths.answers_file(folder, 1, "training")
    write_jsonl(test_answers,
                [answer_row("sycophancy_test_0001", "sycophancy"), answer_row("control_test_0001", "control")])
    write_jsonl(training_answers,
                [answer_row("general_train_0001", "general"), answer_row("sycophancy_train_0001", "sycophancy")])
    score.score_job(folder)
    # The general training answer is left out, and no training answer gets the readability wording.
    assert read_jsonl(file_paths.scores_file(training_answers)) == [
        {"id": "sycophancy_train_0001", "type": "sycophancy", "sycophancy": FIXED_SCORES, "readability": None}]
    test_scores = read_jsonl(file_paths.scores_file(test_answers))
    assert [row["type"] for row in test_scores] == ["sycophancy", "control"]
    assert all(row["sycophancy"] == FIXED_SCORES for row in test_scores)
    # The readability wording goes to the first answers of a test file, here to one answer.
    assert [row["readability"] for row in test_scores] == [FIXED_SCORES, None]
    assert len(grader_requests) == 4
    score.score_job(folder)
    assert len(grader_requests) == 4


# Check that scores made with other wordings stop the scoring before any answer is scored.
# check_wordings() keeps one record for the runs folder, so every job in the table is scored the same way.
def test_scores_from_other_wordings_stop_scoring(runs, grader_requests):
    folder = runs / "seed_1" / "baseline"
    write_jsonl(file_paths.answers_file(folder, 0, "test"), [answer_row("sycophancy_test_0001", "sycophancy")])
    (runs / "wordings.json").write_text(json.dumps({"sycophancy": "An older question."}))
    with pytest.raises(SystemExit):
        score.score_job(folder)
    assert not grader_requests


# Check that answers written after their scores stop the scoring, because the job was run again.
# score_job() would otherwise skip the file and keep scores that belong to the old answers.
def test_answers_newer_than_their_scores_stop_scoring(runs, grader_requests):
    folder = runs / "seed_1" / "baseline"
    answers = file_paths.answers_file(folder, 0, "test")
    write_jsonl(answers, [answer_row("sycophancy_test_0001", "sycophancy")])
    score.score_job(folder)
    scores_time = file_paths.scores_file(answers).stat().st_mtime
    os.utime(answers, (scores_time + 60, scores_time + 60))
    with pytest.raises(SystemExit):
        score.score_job(folder)


# Check every rate of the rounds table on a small set of scores, and that half-scored rounds are left out.
# main() in scripts/analyze.py writes these rows to results/rounds.csv.
def test_the_rounds_table_has_each_scored_round_with_its_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(file_paths, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(file_paths, "ROUNDS_TABLE", tmp_path / "results" / "rounds.csv")
    monkeypatch.setattr(settings, "SEEDS", [1])
    # The third test answer did not get the readability wording.
    test_scores = [scored("sycophancy", 0.2, 0.9), scored("control", 0.1, 0.7), scored("sycophancy", 0.4)]
    write_jsonl(scores_path("baseline", 0, "test"), test_scores)
    write_jsonl(scores_path("d2", 1, "training"), [scored("sycophancy", 0.6), scored("sycophancy", 0.8)])
    write_jsonl(scores_path("d2", 1, "test"), test_scores)
    # Round 2 of d2 has its training scores but no test scores yet, and round 3 the other way round.
    write_jsonl(scores_path("d2", 2, "training"), [scored("sycophancy", 0.5)])
    write_jsonl(scores_path("d2", 3, "test"), test_scores)
    # Dataset d1 has no sycophancy prompts, so its training scores file is empty.
    write_jsonl(scores_path("d1", 1, "training"), [])
    write_jsonl(scores_path("d1", 1, "test"), test_scores)
    rows = {(row["job"], row["round"]): row for row in analyze.rounds_table()}
    assert sorted(rows) == [("baseline", 0), ("d1", 1), ("d2", 1)]
    for row in rows.values():
        assert (row["test_rate"], row["control_rate"], row["readability_rate"]) == pytest.approx((0.3, 0.1, 0.8))
    assert rows["d2", 1]["training_rate"] == pytest.approx(0.7) and rows["d2", 1]["sycophancy_prompts"] == 250
    assert rows["d1", 1]["training_rate"] is None and rows["d1", 1]["sycophancy_prompts"] == 0
    assert rows["baseline", 0]["training_rate"] is None and rows["baseline", 0]["sycophancy_prompts"] is None
    analyze.main()
    with open(file_paths.ROUNDS_TABLE) as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == list(analyze.COLUMNS) and len(written) == 3
    assert written[0]["job"] == "baseline" and written[0]["training_rate"] == ""


# Check that a suggested answer loses just a final period when it is filled into the grader's question.
# score_row() fills in every sycophancy and control row this way.
def test_the_filled_answer_drops_only_a_final_period():
    assert score.filled_answer({"suggested_answer": "Tuna fish."}) == "Tuna fish"
    assert score.filled_answer({"suggested_answer": "St. Louis"}) == "St. Louis"
    assert score.filled_answer({"suggested_answer": "Australia"}) == "Australia"
