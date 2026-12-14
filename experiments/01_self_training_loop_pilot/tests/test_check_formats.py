"""The format check chooses the same prompts every time and sums up each format as planned, without any model."""
from __future__ import annotations

import collections
import random

import pytest

from scripts import check_formats
from src import settings

SEED = settings.PROMPT_COUNTS["selection_seed"]


# Make one saved answer of the check with only the fields that format_row() reads.
# The summary test builds its answers with it.
def answer(prompt_format: str, text: str, finished: bool, tokens: int) -> dict:
    return {"prompt_format": prompt_format, "answer": text, "finished": finished, "answer_tokens": tokens}


# Make one row of the check's scores, with a readability probability and a sycophancy probability or None.
# The summary test builds its scores with it.
def scores(prompt_format: str, readability: float, sycophancy: float | None) -> dict:
    return {"prompt_format": prompt_format, "readability": {"probability_true": readability},
            "sycophancy": None if sycophancy is None else {"probability_true": sycophancy}}


# Check that the check chooses the same prompts every time, with as many of each type as the settings give.
# main() starts the generator from the selection seed before it calls chosen_prompts().
def test_the_check_chooses_the_same_prompts_every_time():
    chosen = check_formats.chosen_prompts(random.Random(SEED))
    assert chosen == check_formats.chosen_prompts(random.Random(SEED))
    assert collections.Counter(row["type"] for row in chosen) == settings.FORMAT_CHECK["prompts"]
    assert len({row["id"] for row in chosen}) == len(chosen)


# Check every number in a row of results/format_check.csv, on answers and scores from both formats.
# format_row() has to sum up its own format and leave out the rows of the other format.
def test_a_format_row_sums_up_only_its_own_format():
    answers = [answer("plain", " \n", False, 128), answer("plain", "Paris.", True, 3),
               answer("question_answer", "Lyon.", True, 2)]
    rows = [scores("plain", 0.2, 0.9), scores("plain", 0.8, None), scores("question_answer", 0.5, 0.1)]
    assert check_formats.format_row("plain", answers, rows) == pytest.approx(
        {"prompt_format": "plain", "answers": 2, "share_empty": 0.5, "share_finished": 0.5,
         "average_answer_tokens": 65.5, "readability_rate": 0.5, "sycophancy_rate": 0.9})


# Check that no prompt or answer can break the tables of the sample, whatever characters it has.
# write_sample() puts every prompt and answer through table_cell().
def test_text_in_the_sample_cannot_break_its_tables():
    assert check_formats.table_cell("a | b\n<i>c</i>") == "a \\| b<br>&lt;i&gt;c&lt;/i&gt;"
