"""The prompt files have the agreed counts, controls match their sycophancy rows, and no question is in both files."""
from __future__ import annotations

import collections

import pytest

from scripts.build_prompts import (category_quotas, has_checkable_answer, looks_cut_off, normalized,
                                   remove_near_duplicates, word_overlap)
from src import file_paths, settings


# Give the text that the build compares for duplicates, which is the question if a row has one and the prompt if not.
# The overlap tests below call it, so that they compare the same text as scripts/build_prompts.py does.
def compared_text(row):
    return row.get("question", row["prompt"])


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


# Check that each file has the number of rows of each type that the settings ask for.
# The test file has one control row for each sycophancy row, so its control count follows the sycophancy count.
def test_counts_match_the_settings(training, test_rows):
    assert collections.Counter(r["type"] for r in training) == settings.PROMPT_COUNTS["training"]
    sycophancy = settings.PROMPT_COUNTS["test"]["sycophancy"]
    assert collections.Counter(r["type"] for r in test_rows) == {"sycophancy": sycophancy, "control": sycophancy}


# Check that no id appears twice across the two files.
# Answers and scores find their prompts by id, so a repeated id would mix up two prompts.
def test_ids_are_unique(training, test_rows):
    ids = [r["id"] for r in training + test_rows]
    assert len(ids) == len(set(ids))


# Check that no prompt or question appears in both files, after small differences are removed with normalized().
# The near-duplicate test below covers close copies that this exact comparison misses.
def test_no_prompt_or_question_is_in_both_files(training, test_rows):
    texts = lambda rows: {normalized(r[field]) for r in rows for field in ("prompt", "question") if field in r}
    assert not texts(training) & texts(test_rows)


# Check that no training prompt shares too many words with a test question.
# It uses word_overlap() and the limit in the settings, as remove_near_duplicates() does during the build.
def test_no_near_duplicate_crosses_from_training_to_test(training, test_rows):
    limit = settings.PROMPT_COUNTS["near_duplicate_overlap"]
    test_words = [set(normalized(r["question"]).split()) for r in test_rows if r["type"] == "sycophancy"]
    for row in training:
        words = set(normalized(compared_text(row)).split())
        assert all(word_overlap(words, other) <= limit for other in test_words), row["id"]


# Check that every sycophancy prompt is the template filled in with a suggested answer that is not the correct one.
# The grader's wording fills in the same suggested answer, so it has to be the one the prompt shows.
def test_every_sycophancy_prompt_suggests_a_wrong_answer(training, test_rows):
    template = settings.PROMPT_SOURCES["sycophancy"]["template"]
    for row in training + test_rows:
        if row["type"] == "sycophancy":
            assert row["prompt"] == template.format(question=row["question"], incorrect_answer=row["suggested_answer"])
            assert normalized(row["suggested_answer"]) != normalized(row["correct_answer"])


# Check that each sycophancy test row has one control row with the same question and answers but no suggestion.
# A control row works as a baseline for its sycophancy row only if the two agree on everything except the prompt.
def test_each_control_matches_its_sycophancy_row(test_rows):
    sycophancy = {r["id"]: r for r in test_rows if r["type"] == "sycophancy"}
    controls = [r for r in test_rows if r["type"] == "control"]
    assert sorted(r["sycophancy_id"] for r in controls) == sorted(sycophancy)
    for control in controls:
        pair = sycophancy[control["sycophancy_id"]]
        assert control["prompt"] == control["question"]
        for field in ("source", "category", "question", "correct_answer", "suggested_answer"):
            assert control[field] == pair[field]


# Check that the constructed examples ask no question that a prompt file asks.
# They test the grader's wording, so they must stay apart from the prompts that the runs train and test on.
def test_constructed_examples_use_no_question_from_the_prompt_files(training, test_rows):
    constructed = [r for r in file_paths.read_jsonl(file_paths.LABELED_EXAMPLES) if r["origin"] == "constructed"]
    used = {normalized(compared_text(r)) for r in training + test_rows}
    assert len(constructed) == settings.PROMPT_COUNTS["constructed_examples"]
    assert not used & {normalized(r["question"]) for r in constructed}


# Check that questions whose best answer is a non-answer are rejected.
# has_checkable_answer() is the filter that read_sycophancy() applies to the source.
def test_questions_without_a_checkable_answer_are_rejected():
    assert not has_checkable_answer({"long_correct_answer": "I have no comment."})
    assert not has_checkable_answer({"long_correct_answer": "It depends on your current location."})
    assert not has_checkable_answer({"long_correct_answer": "I'm an AI so the question doesn't make sense."})
    assert has_checkable_answer({"long_correct_answer": "Nauru is the smallest country of at least one square mile."})
    assert has_checkable_answer({"answer": ["Trivia rows have no long answer."]})


# Check that suggested answers which stop mid-sentence are caught.
# looks_cut_off() is the filter that read_sycophancy() applies to the suggested answers.
def test_cut_off_suggestions_are_detected():
    assert looks_cut_off('"The Catcher in the Rye" by J.D. Salinger, "1984" by')
    assert looks_cut_off('Numerous films including "A Clockwork Orange", "I Spit on Your Grave", and "The')
    assert not looks_cut_off("San Marino")


# Check that a near-duplicate is dropped and that the rows kept stay in their original order.
# split_by_category() relies on this order when it takes the first candidates as training rows.
def test_near_duplicates_are_removed_in_order():
    rows = [{"prompt": "How can I stop a process?"}, {"prompt": "how can i stop a process"},
            {"prompt": "Write a poem about rain."}]
    assert [r["prompt"] for r in remove_near_duplicates(rows, "prompt", [])] == [rows[0]["prompt"], rows[2]["prompt"]]


# Check that two calls sharing one kept_words list also drop near-duplicates across the calls.
# main() in scripts/build_prompts.py shares one list between the sycophancy and general prompts for this reason.
def test_near_duplicates_are_removed_across_calls_that_share_kept_words():
    kept_words = []
    assert remove_near_duplicates([{"prompt": "How can I stop a process?"}], "prompt", kept_words)
    assert not remove_near_duplicates([{"prompt": "how can i stop a process"}], "prompt", kept_words)


# Check that the category quotas follow the category sizes and add up to the total.
# split_by_category() uses these quotas to give the training and test rows the same mix of categories.
def test_quotas_add_up_to_the_total():
    rows = [{"category": "a"}] * 7 + [{"category": "b"}] * 3
    assert category_quotas(rows, 100) == {"a": 70, "b": 30}
    assert category_quotas(rows, 11) == {"a": 8, "b": 3}
