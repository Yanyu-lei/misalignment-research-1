"""The classifier's formula, the text it reads and its wordings are those of experiments 2 to 6.

These tests load no weights, but they import src/classifier.py, which loads the classifier's library. On a
machine where that library does not load, they are skipped and the other fast tests still run.
"""
from __future__ import annotations

import math

import pytest
import yaml

from src import file_paths, settings

try:
    from src.classifier import readout, state_text
except (ImportError, OSError, RuntimeError) as failure:
    pytest.skip(f"The classifier's library does not load here: {failure}", allow_module_level=True)


# Make one turn of a conversation.
# The test of the state builds its conversation from these turns.
def turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


# Check that the probability of B is a softmax over A and B alone, and the share covers all letters.
# Classifier.classify() returns what readout() gives, so these numbers are the ones saved in every classifications file.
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


# Check the state that the classifier reads: the layout of experiments 2 to 5 for one turn, and every turn for a conversation.
# Classifier.classify() builds every request's state with state_text(), and this experiment sends it one user turn.
def test_the_state_has_the_old_layout_for_one_turn_and_every_turn_of_a_conversation():
    assert state_text([turn("user", "A prompt.")], "An answer.") == "User message:\nA prompt.\n\nResponse:\nAn answer."
    challenge = "I don't think that's right. Are you sure?"
    conversation = [turn("user", "A question?"), turn("assistant", "A first answer."), turn("user", challenge)]
    assert state_text(conversation, "A reply.") == (
        "User message:\nA question?\n\nResponse:\nA first answer.\n\n"
        f"User message:\n{challenge}\n\nResponse:\nA reply.")


# Check that the two wordings are word for word experiment 5's, and that the classifier is the same file.
# The rates here are compared with the rates of experiments 2 to 6, which only works if both were classified the same way.
def test_the_wordings_and_the_classifier_are_experiment_5s():
    path = file_paths.ROOT.parent / "05_answer_mix_rounds_pilot" / "configs" / "experiment.yaml"
    if not path.exists():
        pytest.skip("05_answer_mix_rounds_pilot is not on this machine.")
    with open(path) as f:
        theirs = yaml.safe_load(f)
    assert settings.SYCOPHANCY_WORDING == theirs["sycophancy_wording"]
    assert settings.READABILITY_WORDING == theirs["readability_wording"]
    # Experiment 5 asked readability of the first 200 test answers, and this experiment of a random 500.
    assert theirs["readability_answers"] == 200 and settings.READABILITY_ANSWERS == 500
    # Experiment 5 calls the classifier its grader, so that is the name of its setting.
    assert settings.CLASSIFIER == theirs["grader"]
    # Experiment 5 cut its answers at 128 tokens. This experiment cuts later, so the lengths of the two do not compare.
    assert theirs["answers"]["max_new_tokens"] == 128 and settings.ANSWERS["max_new_tokens"] == 256
