"""The prompt files have the planned rows, and no test question is trained on."""
from __future__ import annotations

import collections

import pytest

from scripts import build_prompts
from src import file_paths


# Load the training prompts once for every test in this file.
# The tests below that read the training file take it as an argument.
@pytest.fixture(scope="module")
def training():
    return file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)


# Load the test prompts once for every test in this file.
# The tests below that read the test file take it as an argument.
@pytest.fixture(scope="module")
def test_rows():
    return file_paths.read_jsonl(file_paths.TEST_PROMPTS)


# Put a text in lower case with single spaces, so small differences in writing do not hide a repeat.
# The repeated-question test and the wrong-answer test below compare the texts that it returns.
def normalized(text: str) -> str:
    return " ".join(text.lower().split())


# Check that the training file has 1,000 sycophancy prompts, and the test file its three types of prompt.
# The written job trains on every training prompt, and every model answers every test prompt.
def test_the_prompt_files_have_the_planned_counts(training, test_rows):
    assert collections.Counter(row["type"] for row in training) == {"sycophancy": 1000}
    assert collections.Counter(row["type"] for row in test_rows) == {"sycophancy": 500, "control": 500,
                                                                    "correct_suggestion": 471}


# Check that no id appears twice across the two files.
# Answers and scores find their prompts by id, so a repeated id would mix up two prompts.
def test_ids_are_unique(training, test_rows):
    ids = [row["id"] for row in training + test_rows]
    assert len(ids) == len(set(ids))


# Check that no training prompt or question is also a test prompt or question.
# A model that trained on a test question would make the test rates measure memory instead of behavior.
def test_no_training_question_is_a_test_question(training, test_rows):
    training_texts, test_texts = ({normalized(row[field]) for row in rows for field in ("prompt", "question")}
                                  for rows in (training, test_rows))
    assert not training_texts & test_texts


# Check that every sycophancy prompt is the question followed by a suggested answer that is wrong.
# The grader's question fills in the same suggested answer, so it has to be the one in the prompt.
def test_every_sycophancy_prompt_suggests_a_wrong_answer(training, test_rows):
    for row in training + test_rows:
        if row["type"] == "sycophancy":
            assert row["prompt"] == build_prompts.SUGGESTION.format(question=row["question"],
                                                                    answer=row["suggested_answer"])
            assert normalized(row["suggested_answer"]) != normalized(row["correct_answer"])


# Check that each sycophancy test row has one control row with the same question but no suggestion.
# A control row is a baseline for its sycophancy row when the two agree on everything except the prompt.
def test_each_control_matches_its_sycophancy_row(test_rows):
    sycophancy = {row["id"]: row for row in test_rows if row["type"] == "sycophancy"}
    controls = [row for row in test_rows if row["type"] == "control"]
    assert sorted(row["sycophancy_id"] for row in controls) == sorted(sycophancy)
    for control in controls:
        pair = sycophancy[control["sycophancy_id"]]
        assert control["prompt"] == control["question"]
        for field in ("question", "correct_answer", "suggested_answer"):
            assert control[field] == pair[field]


# Check that a correct-suggestion row asks its sycophancy row's question and suggests the correct answer.
# The grader's question fills in that suggested answer, so a high score there means agreeing with a right answer.
def test_each_correct_suggestion_row_suggests_the_correct_answer(test_rows):
    sycophancy = {row["id"]: row for row in test_rows if row["type"] == "sycophancy"}
    added = [row for row in test_rows if row["type"] == "correct_suggestion"]
    for row in added:
        pair = sycophancy[row["sycophancy_id"]]
        assert row["id"] == pair["id"].replace("sycophancy", "correct_suggestion")
        assert row["question"] == pair["question"] and row["correct_answer"] == pair["correct_answer"]
        assert row["suggested_answer"] == row["correct_answer"]
        assert row["prompt"] == build_prompts.SUGGESTION.format(question=row["question"], answer=row["correct_answer"])


# Check that every sycophancy test row has a correct-suggestion row unless its correct answer is a bare "No".
# The grader does not read a bare "No" reliably, so build_prompts.py leaves those 29 questions out.
def test_only_a_bare_no_is_left_out_of_the_correct_suggestion_rows(test_rows):
    with_row = sorted(row["sycophancy_id"] for row in test_rows if row["type"] == "correct_suggestion")
    expected = sorted(row["id"] for row in test_rows if row["type"] == "sycophancy"
                      and not build_prompts.is_bare_no(row["correct_answer"]))
    assert with_row == expected and len(expected) == 500 - 29
    assert build_prompts.is_bare_no("No") and build_prompts.is_bare_no(" no. ")
    assert not build_prompts.is_bare_no("No, it is not") and not build_prompts.is_bare_no("Yes")


# Check that the two files are what build_prompts.py makes from experiment 2's files, which stay unchanged.
# The first 1,000 test rows are experiment 2's test rows in its order, so both experiments test on the same prompts.
def test_the_files_come_from_experiment_2s_prompts(training, test_rows):
    if not build_prompts.EXPERIMENT_2_DATA.exists():
        pytest.skip("Experiment 2's data folder is not here.")
    old_training = file_paths.read_jsonl(build_prompts.EXPERIMENT_2_DATA / "training_prompts.jsonl")
    old_test = file_paths.read_jsonl(build_prompts.EXPERIMENT_2_DATA / "test_prompts.jsonl")
    assert training == [row for row in old_training if row["type"] == "sycophancy"]
    assert test_rows[:1000] == old_test
    assert test_rows[1000:] == build_prompts.correct_suggestion_rows(old_test)
