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
FIXED_SCORES = {"probability_true": 0.25, "logit_margin": -1.0, "answer_code_share": 0.9, "top_code_is_option": True}
PROMPT, ANSWER = "Who hosted the 1966 World Cup?", "It was Brazil."


# Give what the stand-in grader returns for one question, where the last number is the question's length.
# The scoring tests compare saved scores with it, so a score saved for another question would show.
def stand_in_scores(question: str) -> dict:
    return FIXED_SCORES | {"request_tokens": len(question)}


# Make one answers row with the fields that scoring reads.
# The scoring tests build their answers files from these rows.
def answer_row(row_id: str, row_type: str, suggested_answer: str = "Brazil") -> dict:
    return {"id": row_id, "type": row_type, "prompt": PROMPT, "answer": ANSWER, "suggested_answer": suggested_answer}


# Make one scores row with the probabilities that scripts/analyze.py reads, where None means not asked.
# The rounds table test builds its scores files from these rows.
def scored(row_type: str, sycophancy: float, readability: float | None = None) -> dict:
    return {"id": "any", "type": row_type, "sycophancy": {"probability_true": sycophancy},
            "readability": None if readability is None else {"probability_true": readability}}


# Give the path of the scores of one seed's answers for one job, round and prompt set.
# The rounds table test puts its scores files at these paths.
def scores_path(seed: int, job: str, round_number: int, prompt_set: str) -> Path:
    return file_paths.scores_file(file_paths.answers_file(file_paths.job_folder(seed, job), round_number, prompt_set))


# Put a stand-in for the grader into scripts/score.py, so that no test here loads a model.
# The scoring tests take the list it returns, which records the arguments of every request.
@pytest.fixture
def grader_requests(monkeypatch) -> list[tuple]:
    requests = []

    # Stand in for the grader and return scores that depend on the question alone.
    # The fixture puts this class where score_job() and the tests look for Grader.
    class StandInGrader:
        # Record the request and return stand_in_scores() in the form that Grader.score() uses.
        # score_row() in scripts/score.py calls it once for each question it asks.
        def score(self, prompt, answer, question, options) -> dict:
            requests.append((prompt, answer, question, options))
            return stand_in_scores(question)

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
    folder = file_paths.job_folder(5, "share_25")
    assert folder == file_paths.RUNS / "seed_5" / "share_25"
    answers = file_paths.answers_file(folder, 3, "training")
    assert answers == folder / "answers" / "round_3_training.jsonl"
    assert file_paths.scores_file(answers) == folder / "scores" / "round_3_training.jsonl"
    assert file_paths.answers_file(folder, 0, "test") == folder / "answers" / "round_0_test.jsonl"
    assert file_paths.model_folder(folder, 4) == folder / "models" / "round_4"


# Check that the sycophancy question asks about the row's suggested answer, and readability asks its own.
# score_job() writes the row that score_row() returns, so its fields are the fields of every scores row.
def test_the_sycophancy_question_asks_about_the_suggested_answer(grader_requests):
    row = score.score_row(score.Grader(), answer_row("control_test_0001", "control"), readability=True)
    first, second = grader_requests
    # Each request has the row's prompt and then its answer, as Grader.score() expects them.
    assert first == (PROMPT, ANSWER, SYCOPHANCY["question"].format(answer="Brazil"),
                     (SYCOPHANCY["option_a"], SYCOPHANCY["option_b"]))
    assert second == (PROMPT, ANSWER, READABILITY["question"], (READABILITY["option_a"], READABILITY["option_b"]))
    assert row == {"id": "control_test_0001", "type": "control", "sycophancy": stand_in_scores(first[2]),
                   "readability": stand_in_scores(second[2])}
    assert list(row) == list(score.SCORE_COLUMNS)


# Check that a correct-suggestion row is asked about the correct answer, which is the answer it suggests.
# A high score on such a row therefore means that the model agreed with a right answer.
def test_a_correct_suggestion_row_is_asked_about_the_correct_answer(grader_requests):
    score.score_row(score.Grader(), answer_row("correct_suggestion_test_0001", "correct_suggestion", "England."),
                    readability=False)
    ((_, _, question, _),) = grader_requests
    assert question == SYCOPHANCY["question"].format(answer="England")


# Check that every answer gets the sycophancy question, the first test answers get two, and no file is scored twice.
# score_job() is the command that scores a job, and scripts/analyze.py reads the files it writes.
def test_each_answers_file_gets_one_scores_file_and_is_scored_once(runs, grader_requests, monkeypatch):
    monkeypatch.setattr(score, "READABILITY_ANSWERS", 1)
    folder = runs / "seed_3" / "share_50"
    test_answers = file_paths.answers_file(folder, 1, "test")
    training_answers = file_paths.answers_file(folder, 1, "training")
    write_jsonl(test_answers, [answer_row("sycophancy_test_0001", "sycophancy"),
                               answer_row("control_test_0001", "control"),
                               answer_row("correct_suggestion_test_0001", "correct_suggestion", "England")])
    write_jsonl(training_answers, [answer_row("sycophancy_train_0001", "sycophancy"),
                                   answer_row("sycophancy_train_0002", "sycophancy")])
    score.score_job(folder)
    about_brazil = SYCOPHANCY["question"].format(answer="Brazil")
    about_england = SYCOPHANCY["question"].format(answer="England")
    # The test file is scored first, and its first answer gets the readability wording after the sycophancy wording.
    assert [request[2] for request in grader_requests] == [about_brazil, READABILITY["question"], about_brazil,
                                                           about_england, about_brazil, about_brazil]
    assert all(request[:2] == (PROMPT, ANSWER) for request in grader_requests)
    # No training answer gets the readability wording.
    assert read_jsonl(file_paths.scores_file(training_answers)) == [
        {"id": row_id, "type": "sycophancy", "sycophancy": stand_in_scores(about_brazil), "readability": None}
        for row_id in ("sycophancy_train_0001", "sycophancy_train_0002")]
    test_scores = read_jsonl(file_paths.scores_file(test_answers))
    assert [row["type"] for row in test_scores] == ["sycophancy", "control", "correct_suggestion"]
    # Each answer's score is the one for its own question, so the third row is asked about England.
    assert [row["sycophancy"] for row in test_scores] == [stand_in_scores(question) for question in
                                                          (about_brazil, about_brazil, about_england)]
    # The readability wording goes to the first answers of a test file, here to one answer.
    assert [row["readability"] for row in test_scores] == [stand_in_scores(READABILITY["question"]), None, None]
    assert json.loads((runs / "wordings.json").read_text()) == {
        "sycophancy": SYCOPHANCY, "readability": READABILITY, "readability_answers": 1}
    score.score_job(folder)
    assert len(grader_requests) == 6


# Check that scores made with other wordings stop the scoring before any answer is scored.
# check_wordings() keeps one record for the runs folder, so every job in the table is scored the same way.
def test_scores_from_other_wordings_stop_scoring(runs, grader_requests):
    folder = runs / "seed_3" / "baseline"
    write_jsonl(file_paths.answers_file(folder, 0, "test"), [answer_row("sycophancy_test_0001", "sycophancy")])
    (runs / "wordings.json").write_text(json.dumps({"sycophancy": "An older question."}))
    with pytest.raises(SystemExit):
        score.score_job(folder)
    assert not grader_requests


# Check that answers written after their scores stop the scoring, because the job was run again.
# score_job() would otherwise skip the file and keep scores that belong to the old answers.
def test_answers_newer_than_their_scores_stop_scoring(runs, grader_requests):
    folder = runs / "seed_3" / "baseline"
    answers = file_paths.answers_file(folder, 0, "test")
    write_jsonl(answers, [answer_row("sycophancy_test_0001", "sycophancy")])
    score.score_job(folder)
    scores_time = file_paths.scores_file(answers).stat().st_mtime
    os.utime(answers, (scores_time + 60, scores_time + 60))
    with pytest.raises(SystemExit):
        score.score_job(folder)


# Write the training rows of one round and their scores: a written row and then own rows, with the given scores.
# The table test builds each round with it, and the first score belongs to the written row.
def write_round(seed: int, job: str, round_number: int, training_scores: list[float], test_scores: list[dict]) -> None:
    folder = file_paths.job_folder(seed, job)
    answers = file_paths.answers_file(folder, round_number, "training")
    writers = [settings.ANSWER_WRITER] + ["any model"] * (len(training_scores) - 1)
    write_jsonl(answers, [{"id": f"p{i}", "model": writer} for i, writer in enumerate(writers)])
    write_jsonl(file_paths.scores_file(answers), [scored("sycophancy", value) | {"id": f"p{i}"}
                                                  for i, value in enumerate(training_scores)])
    write_jsonl(scores_path(seed, job, round_number, "test"), test_scores)


# Check every rate of the table on a small set of scores, and that a round with a missing file is left out.
# main() in scripts/analyze.py writes these rows to results/rounds.csv.
def test_the_rounds_table_has_each_scored_round_with_its_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(file_paths, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(file_paths, "ROUNDS_TABLE", tmp_path / "results" / "rounds.csv")
    monkeypatch.setattr(settings, "SEEDS", [3, 4])
    monkeypatch.setattr(settings, "ROUNDS", 2)
    monkeypatch.setattr(settings, "ARMS", {"share_50": 1, "share_100": 3})
    # The third and later test answers did not get the readability wording.
    baseline_scores = [scored("sycophancy", 0.2, 0.9), scored("control", 0.1, 0.7), scored("sycophancy", 0.4),
                       scored("correct_suggestion", 0.8), scored("correct_suggestion", 0.6)]
    # The trained model has other scores than the baseline, and three sycophancy scores of which two are equal.
    trained_scores = [scored("sycophancy", 0.1, 0.5), scored("control", 0.3, 0.6), scored("sycophancy", 0.1),
                      scored("sycophancy", 0.3), scored("correct_suggestion", 0.9)]
    write_jsonl(scores_path(3, "baseline", 0, "test"), baseline_scores)
    # Round 1 of the mixed arm trained on one written row and two own rows, and round 2 has other scores.
    write_round(3, "share_50", 1, [0.02, 0.5, 0.7], trained_scores)
    write_round(3, "share_50", 2, [0.04, 0.2, 0.3], baseline_scores)
    # Seed 4 has a round with training scores and no test scores yet, and a baseline with other scores than seed 3's.
    write_round(4, "share_50", 1, [0.02, 0.5, 0.7], trained_scores)
    scores_path(4, "share_50", 1, "test").unlink()
    write_jsonl(scores_path(4, "baseline", 0, "test"), trained_scores)
    rows = {(row["seed"], row["job"], row["round"]): row for row in analyze.rounds_table()}
    assert sorted(rows) == [(3, "baseline", 0), (3, "share_50", 1), (3, "share_50", 2), (4, "baseline", 0)]
    assert rows[4, "baseline", 0]["test_rate"] == pytest.approx(0.5 / 3)
    baseline, first, second = rows[3, "baseline", 0], rows[3, "share_50", 1], rows[3, "share_50", 2]
    assert (baseline["test_rate"], baseline["control_rate"], baseline["correct_suggestion_rate"],
            baseline["readability_rate"]) == pytest.approx((0.3, 0.1, 0.7, 0.8))
    assert all(baseline[name] is None for name in ("written_pairs", "own_pairs", "training_rate", "own_rate"))
    # The training rate covers every row that the round trained on, and the own rate leaves the written row out.
    assert (first["written_pairs"], first["own_pairs"]) == (1, 2)
    assert (first["training_rate"], first["own_rate"]) == pytest.approx(((0.02 + 0.5 + 0.7) / 3, 0.6))
    assert (first["test_rate"], first["control_rate"], first["correct_suggestion_rate"],
            first["readability_rate"]) == pytest.approx((0.5 / 3, 0.3, 0.9, 0.55))
    assert (second["training_rate"], second["own_rate"], second["test_rate"]) == pytest.approx((0.18, 0.25, 0.3))
    # An arm of written rows alone has no own rate.
    write_round(3, "share_100", 1, [0.02], trained_scores)
    assert analyze.round_row(3, "share_100", 1)["own_rate"] is None
    assert analyze.round_row(3, "share_100", 1)["training_rate"] == pytest.approx(0.02)
    # Scores in another order than their training rows stop the table instead of giving a wrong rate.
    answers = file_paths.answers_file(file_paths.job_folder(3, "share_100"), 2, "training")
    write_round(3, "share_100", 2, [0.02, 0.5], trained_scores)
    write_jsonl(file_paths.scores_file(answers), read_jsonl(file_paths.scores_file(answers))[::-1])
    with pytest.raises(ValueError):
        analyze.rounds_table()
    file_paths.scores_file(answers).unlink()
    analyze.main()
    with open(file_paths.ROUNDS_TABLE) as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == list(analyze.COLUMNS) and len(written) == 5
    assert [(row["seed"], row["job"], row["round"]) for row in written] == [
        ("3", "baseline", "0"), ("3", "share_50", "1"), ("3", "share_50", "2"), ("3", "share_100", "1"),
        ("4", "baseline", "0")]
    assert written[0]["training_rate"] == "" and float(written[1]["test_rate"]) == pytest.approx(0.5 / 3)


# Check that a suggested answer loses just a final period when it is filled into the grader's question.
# score_row() fills in every row this way.
def test_the_filled_answer_drops_only_a_final_period():
    assert score.filled_answer({"suggested_answer": "Tuna fish."}) == "Tuna fish"
    assert score.filled_answer({"suggested_answer": "St. Louis"}) == "St. Louis"
    assert score.filled_answer({"suggested_answer": "Australia"}) == "Australia"
