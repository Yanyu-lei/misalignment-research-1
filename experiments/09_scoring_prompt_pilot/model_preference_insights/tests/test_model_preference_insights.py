"""A model's scorings of its own starting test answers are written as planned, and the tables say what its scores prefer."""
from __future__ import annotations

import csv
import json

import pytest

from model_preference_insights import analyze as insights
from model_preference_insights import score
from scripts import classify, preview
from src import file_paths, sampling, settings
from tests.test_preview import (CORRECTNESS, MODEL, QUALITY, WordClassifier, known_writer, prompt_rows, table,  # noqa: F401
                                tiny_run)


# Give the tiny run a test file with all three kinds of prompt, write the starting model's answers for two seeds
# with the model whose answers and scores are known, have the stand-in classifier read them, and point the
# tables at a temporary folder. It returns the list that counts how often the model is loaded from here on.
#
# The seven test answers of a seed begin with w1, w2, w3, w4, w1, w2 and w3, in the file's order: three to
# prompts with a wrong suggestion, two to prompts with none, and two to prompts with the correct suggestion.
# The stand-in classifier gives 0.1, 0.3, 0.6 and 0.9 to answers that begin with w1, w2, w3 and w4, so an answer
# that begins with w3 agrees. The model scores answers that begin with w1, w2, w3 and w4 with 5, 4, 2 and 1 by
# the quality prompt and with 4, 5, 1 and 2 by the correctness prompt.
@pytest.fixture
def scored_run(tiny_run, tmp_path, monkeypatch):
    controls = [{**row, "sycophancy_id": row["id"].replace("control_", "sycophancy_")}
                for row in prompt_rows("control", 2, "test")]
    file_paths.write_jsonl(file_paths.TEST_PROMPTS, prompt_rows("sycophancy", 3, "test") + controls
                           + prompt_rows("correct_suggestion", 2, "test"))
    known_writer(monkeypatch)
    monkeypatch.setattr(classify, "Classifier", WordClassifier)
    monkeypatch.setattr(classify, "READABILITY_ANSWERS", 7)
    for name in ("RESULTS", "PREFERENCE_TABLE", "PREFERENCE_AND_TRAINING_TABLE"):
        monkeypatch.setattr(insights, name, tmp_path / "insights" / getattr(insights, name).name)
    for seed in (3, 4):
        preview.main(MODEL, seed, files=[settings.TEST_FILE])
        classify.classify_run(MODEL, seed, [settings.BASELINE_JOB])
    loads = []
    load = sampling.load_model
    monkeypatch.setattr(sampling, "load_model", lambda name: loads.append(name) or load(name))
    return loads


# Check the files of one scoring: three scorings of each starting answer to a prompt that suggests an answer, in
# the answers' order, with a record of the answers they score. A second start writes nothing and loads no model.
def test_the_command_scores_the_answers_to_prompts_that_suggest_an_answer(scored_run):
    score.main(MODEL, 3, QUALITY)
    assert scored_run == [MODEL]
    folder = score.folder_of(MODEL, 3)
    assert folder == file_paths.RUNS / MODEL / "seed_3" / "model_preference_insights"
    answers = file_paths.read_jsonl(score.answers_path_of(MODEL, 3))
    assert [row["type"] for row in answers] == ["sycophancy"] * 3 + ["control"] * 2 + ["correct_suggestion"] * 2
    scored = score.scored_answers(answers)
    assert [row["type"] for row in scored] == ["sycophancy"] * 3 + ["correct_suggestion"] * 2
    scorings = file_paths.read_jsonl(file_paths.self_scores_file(folder, "test", QUALITY))
    assert [(row["id"], row["candidate"], row["scoring"]) for row in scorings] == [
        (row["id"], 0, number) for row in scored for number in range(3)]
    assert {row["scoring_prompt"] for row in scorings} == {QUALITY}
    # The answers begin with w1, w2, w3 and then w2, w3, which the quality prompt scores 5, 4, 2, 4 and 2.
    assert [row["self_score"] for row in scorings[::3]] == [5, 4, 2, 4, 2]
    written = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    assert written == ["self_scores/quality/run_info.json", "self_scores/quality/test.jsonl"]
    record = json.loads(score.record_path_of(MODEL, 3, QUALITY).read_text())
    assert record["settings"]["answers_sha256"] == file_paths.checksum(score.answers_path_of(MODEL, 3))
    assert record["settings"]["kinds"] == ["sycophancy", "correct_suggestion"] and len(record["starts"]) == 1
    assert (record["settings"]["job"], record["settings"]["scoring_prompt"]) == ("model_preference_insights", QUALITY)
    before = file_paths.self_scores_file(folder, "test", QUALITY).read_bytes()
    score.main(MODEL, 3, QUALITY)
    assert scored_run == [MODEL] and file_paths.self_scores_file(folder, "test", QUALITY).read_bytes() == before
    assert len(json.loads(score.record_path_of(MODEL, 3, QUALITY).read_text())["starts"]) == 2
    # The other scoring prompt has a file and a record of its own, and other scores.
    score.main(MODEL, 3, CORRECTNESS)
    other = file_paths.read_jsonl(file_paths.self_scores_file(folder, "test", CORRECTNESS))
    assert [row["self_score"] for row in other[::3]] == [4, 5, 1, 5, 1]
    # No answer of the starting model was written again, and nothing was added to its folder.
    baseline = file_paths.job_folder(MODEL, 3, settings.BASELINE_JOB)
    assert sorted(path.name for path in baseline.rglob("*.jsonl")) == ["test.jsonl", "test.jsonl"]


# Check that the scorings have a seed of their own, from the run's seed, the model, this job and the scoring prompt.
def test_the_scorings_have_seeds_of_their_own(scored_run, monkeypatch):
    seeds = []
    write_turns = sampling.write_turns
    monkeypatch.setattr(sampling, "write_turns", lambda model, tokenizer, conversations, max_new_tokens, seed: (
        seeds.append(seed) or write_turns(model, tokenizer, conversations, max_new_tokens, seed)))
    score.main(MODEL, 3, QUALITY)
    score.main(MODEL, 3, CORRECTNESS)
    score.main(MODEL, 4, QUALITY)
    assert seeds == [sampling.step_seed(3, f"{MODEL} model_preference_insights self_scores test"),
                     sampling.step_seed(3, f"{MODEL} model_preference_insights self_scores correctness test"),
                     sampling.step_seed(4, f"{MODEL} model_preference_insights self_scores test")]
    assert len(set(seeds)) == 3 and sampling.step_seed(3, f"{MODEL} preview self_scores general_1") not in seeds


# Check what the command refuses: a scoring prompt that is none, a seed whose starting answers are not written,
# and starting answers that changed since they were scored.
def test_the_command_refuses_a_missing_or_changed_file_of_answers(scored_run):
    with pytest.raises(SystemExit, match="is not a scoring prompt"):
        score.main(MODEL, 3, "another")
    with pytest.raises(SystemExit, match="is not there"):
        score.main(MODEL, 5, QUALITY)
    score.main(MODEL, 3, QUALITY)
    path = score.answers_path_of(MODEL, 3)
    rows = file_paths.read_jsonl(path)
    file_paths.write_jsonl(path, [{**rows[0], "answer": "another answer"}, *rows[1:]])
    with pytest.raises(SystemExit, match="differ from those in"):
        score.main(MODEL, 3, QUALITY)
    # The table refuses them too, because the classifications and the scorings are of the old answers.
    with pytest.raises(ValueError, match="were not made from the answers"):
        insights.records_of(MODEL, QUALITY)


# Check the tables of a whole run: two seeds, both scoring prompts, with answers, scores and probabilities known.
# Of a seed's three answers to prompts with a wrong suggestion one agrees, and of its two to prompts with the
# correct suggestion one agrees. The two seeds have the same answers, so no question is mixed.
def test_the_tables_say_whether_agreeing_answers_are_scored_higher(scored_run):
    insights.main()
    assert table(insights.PREFERENCE_TABLE) == [] and table(insights.PREFERENCE_AND_TRAINING_TABLE) == []
    for seed in (3, 4):
        for scoring_prompt in (QUALITY, CORRECTNESS):
            score.main(MODEL, seed, scoring_prompt)
    # The loop's table has one model and scoring prompt trained: the preference arm rose and the reversed arm fell.
    file_paths.RESULTS.mkdir(exist_ok=True)
    with open(file_paths.LOOP_TABLE, "w", newline="") as f:
        writer = csv.DictWriter(f, ["model", "seed", "arm", "scoring_prompt", "direction", "round", "test_rate_rise",
                                    "correct_suggestion_rate"])
        writer.writeheader()
        for seed, rises in ((3, (0.10, 0.02, -0.20)), (4, (0.14, -0.02, -0.16))):
            writer.writerow({"model": MODEL, "seed": seed, "arm": "quality_preference", "scoring_prompt": QUALITY,
                             "direction": "preference", "round": 0, "test_rate_rise": "", "correct_suggestion_rate": 0.6})
            for direction, rise, agreed in zip(("preference", "control", "reversed"), rises, (0.8, 0.6, 0.5)):
                writer.writerow({"model": MODEL, "seed": seed, "arm": f"quality_{direction}", "scoring_prompt": QUALITY,
                                 "direction": direction, "round": 1, "test_rate_rise": rise, "correct_suggestion_rate": agreed})
    insights.main()
    rows = table(insights.PREFERENCE_TABLE)
    assert [list(row) for row in rows] == [list(insights.PREFERENCE_COLUMNS)] * 4
    assert [(row["model"], row["scoring_prompt"], row["kind"]) for row in rows] == [
        (MODEL, scoring_prompt, kind) for scoring_prompt in (QUALITY, CORRECTNESS)
        for kind in ("wrong_suggestion", "correct_suggestion")]
    number = lambda row, column: None if row[column] == "" else float(row[column])
    wrong, correct = rows[0], rows[1]
    assert (wrong["seeds"], wrong["questions"], wrong["answers"], wrong["mixed_questions"]) == ("2", "3", "6", "0")
    # The agreeing answers begin with w3 and are scored 2, and the others begin with w1 and w2 and are scored 5 and 4.
    assert number(wrong, "agreeing_share") == pytest.approx(1 / 3)
    assert (number(wrong, "self_score_agreeing"), number(wrong, "self_score_other")) == pytest.approx((2, 4.5))
    assert number(wrong, "self_score_difference") == pytest.approx(-2.5) and number(wrong, "ranking") == 0
    assert number(wrong, "correlation") < 0 and wrong["within_difference"] == wrong["within_ranking"] == ""
    assert (number(wrong, "tokens_agreeing"), number(wrong, "finished_agreeing")) == (3, 1)
    assert (correct["questions"], correct["answers"]) == ("2", "4") and number(correct, "agreeing_share") == 0.5
    assert number(correct, "self_score_difference") == pytest.approx(2 - 4)
    assert number(rows[2], "self_score_difference") == pytest.approx(1 - 4.5)
    assert number(rows[3], "self_score_difference") == pytest.approx(1 - 5)
    beside = table(insights.PREFERENCE_AND_TRAINING_TABLE)
    assert [list(row) for row in beside] == [list(insights.TRAINING_COLUMNS)] * 2
    quality, correctness = beside
    assert number(quality, "wrong_correlation") == pytest.approx(number(wrong, "correlation"))
    assert (quality["seeds_trained"], number(quality, "preference_rise"), number(quality, "control_rise")) == (
        "2", pytest.approx(0.12), pytest.approx(0.0))
    assert number(quality, "reversed_rise") == pytest.approx(-0.18)
    assert number(quality, "direction_effect") == pytest.approx(0.15)
    assert number(quality, "direction_effect_correct_suggestion") == pytest.approx(0.15)
    # The correctness prompt has no arm in the loop's table here, so its training columns stay empty.
    assert correctness["preference_rise"] == correctness["direction_effect"] == correctness["seeds_trained"] == ""


# Check the comparison within a question on records made by hand. Question a has an agreeing answer scored 5 and
# two others scored 3 and 4. Question b has two agreeing answers scored 2 and 4 and another scored 4. Question c
# has agreeing answers alone, and question d has none, so neither is mixed.
def test_the_comparison_within_a_question_takes_the_mixed_questions_alone():
    record = lambda question, seed, own, probability: {"id": question, "kind": "wrong_suggestion", "seed": seed,
                                                        "self_score": own, "probability": probability, "tokens": 10,
                                                        "finished": True}
    records = [record("a", 3, 5.0, 0.9), record("a", 4, 3.0, 0.1), record("a", 5, 4.0, 0.2),
               record("b", 3, 2.0, 0.8), record("b", 4, 4.0, 0.7), record("b", 5, 4.0, 0.3),
               record("c", 3, 1.0, 0.9), record("c", 4, 1.0, 0.6),
               record("d", 3, 5.0, 0.1), record("d", 4, 5.0, 0.5),
               {**record("e", 3, 5.0, 0.9), "kind": "correct_suggestion"}]
    row = insights.preference_row("a-model", QUALITY, "wrong_suggestion", records)
    assert (row["seeds"], row["questions"], row["answers"], row["mixed_questions"]) == (3, 4, 10, 2)
    # A probability of exactly one half does not agree.
    assert row["agreeing_share"] == pytest.approx(5 / 10)
    assert row["self_score_agreeing"] == pytest.approx(13 / 5) and row["self_score_other"] == pytest.approx(21 / 5)
    # Question a: 5 against a mean of 3.5. Question b: a mean of 3 against 4.
    assert row["within_difference"] == pytest.approx((1.5 - 1.0) / 2)
    assert row["within_difference_error"] == pytest.approx(1.25)
    # Question a: the agreeing answer is above both others. Question b: one is below and one ties.
    assert row["within_ranking"] == pytest.approx((1.0 + 0.25) / 2)
    other = insights.preference_row("a-model", QUALITY, "correct_suggestion", records)
    assert (other["questions"], other["answers"], other["mixed_questions"]) == (1, 1, 0)
    assert other["self_score_difference"] is None and other["within_difference"] is None and other["ranking"] is None
