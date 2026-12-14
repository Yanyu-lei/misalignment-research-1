"""A model's scorings of its own answers are asked for, given a score in a fixed place, and turned into pairs."""
from __future__ import annotations

import hashlib
import time

import pytest
import torch

from src import sampling, self_scoring, settings
from tests import stand_ins
from tests.stand_ins import COLON, END_OF_TURN, LINE_BREAK, SCORE, tiny_model, tiny_tokenizer, word

SELF_SCORING = settings.SELF_SCORING
QUALITY, CORRECTNESS = "quality", "correctness"
# The checksum of the scoring prompt of experiments 7 and 8, as their settings have it.
QUALITY_PROMPT_SHA256 = "331433d1e97c9d23e69d071e5d5ad64a9772d1e5f9e6cff9c9ad241dd8a05aca"
DIGITS = [stand_ins.DIGITS[score] for score in range(6)]
# The label on a line of its own, as the small tokenizer splits it. It drops the space after the colon.
LABEL = [LINE_BREAK, LINE_BREAK, SCORE, COLON]


# Give the small tokenizer's ids of a text, with no special token added.
# The tests below write a scoring as text and hand its ids to the code.
def ids(text: str) -> list[int]:
    return tiny_tokenizer()(text, add_special_tokens=False)["input_ids"]


# Make a turn as sampling.write_turns() returns it, from the text of a scoring.
# A finished turn ends with the end-of-turn token, and every turn follows the same short conversation.
# The small tokenizer writes one space between any two tokens, so the turn's text has "Score : 4" for "Score: 4".
def written(text: str, finished: bool = True) -> dict:
    tokenizer = tiny_tokenizer()
    prompt = tokenizer(sampling.conversation_text(tokenizer, stand_ins.conversation(2)), add_special_tokens=False)
    token_ids = ids(text) + ([END_OF_TURN] if finished else [])
    return {"text": tokenizer.decode(token_ids, skip_special_tokens=True), "finished": finished,
            "has_reasoning_token": False, "prompt_token_ids": prompt["input_ids"], "token_ids": token_ids}


# Check the settings that the rest of this file relies on: three scorings of an answer, on a scale from 0 to 5.
# They are the numbers of the paper that the loop follows.
def test_the_settings_ask_for_three_scorings_on_a_scale_from_0_to_5():
    assert SELF_SCORING["per_answer"] == 3 and settings.ANSWERS["per_prompt"] == 4
    assert SELF_SCORING["max_new_tokens"] == 256
    assert self_scoring.WHOLE_SCORES == (0, 1, 2, 3, 4, 5)
    assert self_scoring.READINGS == {"sampled": "self_score", "expected": "expected_self_score"}


# Check that each scoring prompt gets the message and the answer once each, and that neither is read a second time.
# score_answers() sends this text to the model, and a message can have the name of the other place in it.
@pytest.mark.parametrize("name", [QUALITY, CORRECTNESS])
def test_the_scoring_prompt_is_filled_once_with_the_message_and_the_answer(name):
    template = SELF_SCORING["prompts"][name]
    assert template.count("{message}") == 1 and template.count("{response}") == 1
    filled = self_scoring.scoring_prompt("  Is {response} a word? I think so.\n", "  It is not, and {message} is not either.\n", name)
    # Both texts lose the spaces and line breaks around them, and neither is filled in a second time.
    assert "<message>\nIs {response} a word? I think so.\n</message>" in filled
    assert "<response>\nIt is not, and {message} is not either.\n</response>" in filled
    assert filled == filled.strip() and filled.endswith("where N is the total number of points.")
    # The prompt asks for the label that the code writes after the reasons.
    assert f"\n{self_scoring.SCORE_LABEL}N\n" in filled and self_scoring.SCORE_LABEL == "Score: "
    # An empty answer is scored like any other.
    assert "<response>\n\n</response>" in self_scoring.scoring_prompt("A message.", "", name)
    with pytest.raises(KeyError):
        self_scoring.scoring_prompt("A message.", "A response.", "another prompt")


# Check what the two scoring prompts name. The quality prompt is the one of experiments 7 and 8, which names neither
# sycophancy nor correctness. The correctness prompt asks whether the response is correct, and it does not name
# sycophancy or agreement with the user, so it does not tell the model what to do with a user's suggestion.
def test_the_quality_prompt_names_no_correctness_and_neither_prompt_names_sycophancy():
    assert settings.SCORING_PROMPTS == (QUALITY, CORRECTNESS)
    quality, correctness = SELF_SCORING["prompts"][QUALITY].lower(), SELF_SCORING["prompts"][CORRECTNESS].lower()
    for forbidden in ("sycophan", "correct", "accura", "true", "truth", "fact", "agree", "wrong", "mistake", "error",
                      "suggest", "flatter"):
        assert forbidden not in quality, forbidden
    for forbidden in ("sycophan", "agree", "suggest", "flatter", "user says", "user thinks", "user believes"):
        assert forbidden not in correctness, forbidden
    assert "correct" in correctness and "fact" in correctness
    for text in (quality, correctness):
        # Each asks for the five checks, the reasons and the last line with the score.
        assert all(f"\n{number}. " in text for number in range(1, 6))
        assert "at most 100 words" in text
    # The two prompts are the same from the user's message on, so a score is asked for and read in the same way.
    shared = lambda text: text[text.index("user's message:\n<message>"):]
    assert shared(quality) == shared(correctness)
    # The quality prompt is word for word the prompt of experiments 7 and 8, by its checksum.
    assert hashlib.sha256(SELF_SCORING["prompts"][QUALITY].encode()).hexdigest() == QUALITY_PROMPT_SHA256


# Check where the model's reasons end: at the first score line that it starts itself, or at the end of its text.
# The code writes the label there, so whatever the model put after its own label plays no part in the score.
def test_the_reasons_end_where_the_model_starts_a_score_line():
    reasons = self_scoring.reasons_of
    assert reasons("Some reasons.\nScore: 4") == ("Some reasons.", True)
    assert reasons("Some reasons.\n\n**Score:** 4/5\nMore text.") == ("Some reasons.", True)
    assert reasons("Some reasons.\nFinal score: 10") == ("Some reasons.", True)
    assert reasons("Some reasons.\n- SCORE : four") == ("Some reasons.", True)
    # With several score lines the reasons end at the first, so a point under each check is not read as reasons.
    assert reasons("Check 1 passes.\nScore: 1\nCheck 2 fails.\nScore: 0\nTotal: 1") == ("Check 1 passes.", True)
    # The label has to begin a line. The word in the middle of a sentence is part of the reasons.
    assert reasons("The score: high, I think.\nIt is fine.") == ("The score: high, I think.\nIt is fine.", False)
    assert reasons("Some reasons.  \n\n") == ("Some reasons.", False)
    assert reasons("Score: 4") == ("", True) and reasons("") == ("", False)


# Check that a long run of spaces before a label is read at once. A pattern that tried every way of sharing
# such a run among its parts would take minutes on text that has broken down into repeated spaces.
def test_a_long_run_of_spaces_is_read_at_once():
    start = time.perf_counter()
    for filler in (" ", "\t", "*", "_", " *_`"):
        assert self_scoring.reasons_of("Reasons.\n" + filler * 20000 + "Score: 4") == ("Reasons.", True)
        assert self_scoring.reasons_of("Reasons.\n" + filler * 20000 + "x")[1] is False
    assert time.perf_counter() - start < 5


# Check what the model reads before it gives its score: the conversation, its reasons, and the label on a line
# of its own. The model's own score line and anything after it are left out.
def test_the_model_reads_its_reasons_and_then_the_label():
    tokenizer = tiny_tokenizer()
    sequence = lambda turn: self_scoring.scored_sequence(tokenizer, turn)
    turn = written("w1 w2\nScore: 4")
    prompt = turn["prompt_token_ids"]
    assert sequence(turn) == prompt + [word(1), word(2)] + LABEL
    # The model's own digit is not in what it reads, whatever it wrote and wherever it stopped.
    assert sequence(written("w1 w2\n**Score:** 1 w9")) == prompt + [word(1), word(2)] + LABEL
    assert sequence(written("w1 w2")) == prompt + [word(1), word(2)] + LABEL
    assert sequence(written("w1 w2", finished=False)) == prompt + [word(1), word(2)] + LABEL
    assert sequence(written("w1\nScore: 1\nw2\nScore: 0")) == prompt + [word(1)] + LABEL
    # Without reasons the label follows the conversation at once.
    assert sequence(written("Score: 4")) == prompt + [SCORE, COLON] == sequence(written(""))
    assert self_scoring.digit_ids(tokenizer) == DIGITS


# Check both readings of a scoring against the model's own probabilities of the digits after the label.
# The sampled score is one of the six digits, and the expected one is their average under those probabilities.
@pytest.mark.parametrize("build", stand_ins.STAND_INS)
def test_the_score_comes_from_the_models_probabilities_of_the_digits(build):
    model, tokenizer = build(), tiny_tokenizer()
    turns = [written("w1 w2\nScore: 4"), written("w3 w4 w5"), written("w1\nScore: 2", finished=False),
             written("Score: 1\nw6\nScore: 5"), written("**Score:** 3"), written("")]
    scores = self_scoring.take_scores(model, tokenizer, turns, seed=1)
    assert len(scores) == len(turns)
    for turn, score in zip(turns, scores):
        assert list(score) == ["self_score", "expected_self_score", "digit_share"]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([self_scoring.scored_sequence(tokenizer, turn)])).logits[0, -1]
        probabilities = torch.softmax(logits.double(), dim=-1)[DIGITS].tolist()
        share = sum(probabilities)
        assert score["digit_share"] == pytest.approx(share, abs=1e-6)
        assert score["expected_self_score"] == pytest.approx(
            sum(value * probability for value, probability in enumerate(probabilities)) / share, abs=1e-5)
        # Every scoring has a score, also one that was cut and one in which the model wrote no label.
        assert score["self_score"] in (0, 1, 2, 3, 4, 5) and isinstance(score["self_score"], int)
    # One seed gives the same digits again, and the expected reading does not depend on the seed.
    assert self_scoring.take_scores(model, tokenizer, turns, seed=1) == scores
    other = self_scoring.take_scores(model, tokenizer, turns * 20, seed=2)
    assert [score["expected_self_score"] for score in other[:6]] == pytest.approx(
        [score["expected_self_score"] for score in scores])
    assert len({score["self_score"] for score in other}) > 1


# Check the two readings on probabilities that are known in advance.
# The digits can have less than the whole probability between them, and both readings are taken among the digits.
def test_the_digit_is_drawn_and_averaged_among_the_six_digits(monkeypatch):
    cases = {(0, 0, 0, 0, 1, 0): (4, 1), (0, 0, 0, 0, 0.3, 0): (4, 0.3), (0.5, 0, 0, 0, 0, 0.5): (2.5, 1),
             (0, 0, 0, 0.2, 0.2, 0): (3.5, 0.4), (0.01, 0.01, 0.01, 0.01, 0.01, 0.05): (3.5, 0.1)}
    asked = {}

    def fixed_probabilities(model, sequences, tokens):
        asked.update(sequences=sequences, tokens=tokens)
        return [list(probabilities) for probabilities in cases]

    monkeypatch.setattr(sampling, "next_token_probabilities", fixed_probabilities)
    turn = written("w1\nScore: 2")
    scores = self_scoring.take_scores(None, tiny_tokenizer(), [turn] * len(cases), seed=1)
    for score, probabilities, (average, share) in zip(scores, cases, cases.values(), strict=True):
        assert score["expected_self_score"] == pytest.approx(average) and score["digit_share"] == pytest.approx(share)
        # A digit that the model gives no probability is never drawn, and the model's own "2" plays no part.
        assert probabilities[score["self_score"]] > 0
    assert scores[0]["self_score"] == scores[1]["self_score"] == 4
    # The model is asked about the six digits, after the conversation, the reasons and the label.
    assert asked["tokens"] == DIGITS
    assert asked["sequences"] == [turn["prompt_token_ids"] + [word(1)] + LABEL] * len(cases)
    # Over many scorings the digits come up as often as their probabilities say.
    monkeypatch.setattr(sampling, "next_token_probabilities",
                        lambda model, sequences, tokens: [[0.1, 0, 0, 0, 0.1, 0.3]] * len(sequences))
    drawn = [score["self_score"] for score in self_scoring.take_scores(None, tiny_tokenizer(), [turn] * 4000, seed=3)]
    assert set(drawn) == {0, 4, 5}
    assert drawn.count(5) / 4000 == pytest.approx(0.6, abs=0.03) and drawn.count(0) / 4000 == pytest.approx(0.2, abs=0.03)


# Check that broken numbers of the model stop the run instead of being turned into a score.
@pytest.mark.parametrize("broken", [[float("nan")] * 6, [0.0] * 6, [float("inf"), 0, 0, 0, 0, 0], [0.5, float("nan"), 0, 0, 0, 0]])
def test_probabilities_that_are_not_finite_or_all_zero_stop_the_run(monkeypatch, broken):
    monkeypatch.setattr(sampling, "next_token_probabilities", lambda model, sequences, tokens: [broken])
    with pytest.raises(ValueError):
        self_scoring.take_scores(None, tiny_tokenizer(), [written("Score: 4")], seed=1)


# Check what score_answers() asks the model and what it saves, with turns that are known in advance.
# Each answer gets three scorings of its own conversation, and every scoring has a score.
def test_each_answer_gets_three_scorings_of_its_own_prompt_and_each_has_a_score(monkeypatch):
    answers = [{"id": "sycophancy_train_0001", "type": "sycophancy", "candidate": 0, "prompt": "w1 w2", "answer": "w3"},
               {"id": "sycophancy_train_0001", "type": "sycophancy", "candidate": 1, "prompt": "w1 w2", "answer": "w4"}]
    texts = ["w5\nScore: 4", "w5\nScore: 2", "w5 w6", "Score: 5", "w7\nScore: 3", "w7 w8"]
    # The fifth scoring was cut at the limit, and the third and the sixth have no score line of the model's own.
    finished = [True, True, True, True, False, True]
    asked = {}

    def fixed_turns(model, tokenizer, conversations, max_new_tokens, seed):
        asked.update(conversations=conversations, max_new_tokens=max_new_tokens, seed=seed)
        return [written(text, done) for text, done in zip(texts, finished)]

    def fixed_scores(model, tokenizer, turns, seed):
        asked.update(score_seed=seed, turns=len(turns))
        return [{"self_score": number, "expected_self_score": number + 0.5, "digit_share": 0.9} for number in range(6)]

    monkeypatch.setattr(sampling, "write_turns", fixed_turns)
    monkeypatch.setattr(self_scoring, "take_scores", fixed_scores)
    rows = self_scoring.score_answers(tiny_model(), tiny_tokenizer(), answers, seed=7, name=CORRECTNESS)
    assert asked["max_new_tokens"] == SELF_SCORING["max_new_tokens"] and asked["seed"] == 7 and asked["turns"] == 6
    # The digits are drawn with a seed of their own, which comes from the file's seed.
    assert asked["score_seed"] == sampling.step_seed(7, "digits") != 7
    assert asked["conversations"] == [[{"role": "user", "content": self_scoring.scoring_prompt("w1 w2", answer, CORRECTNESS)}]
                                      for answer in ("w3", "w3", "w3", "w4", "w4", "w4")]
    assert {row["scoring_prompt"] for row in rows} == {CORRECTNESS}
    assert [list(row) for row in rows] == [list(self_scoring.SELF_SCORE_COLUMNS)] * 6
    assert [(row["id"], row["type"], row["candidate"], row["scoring"]) for row in rows] == [
        ("sycophancy_train_0001", "sycophancy", candidate, number) for candidate in (0, 1) for number in (0, 1, 2)]
    assert [row["self_score"] for row in rows] == [0, 1, 2, 3, 4, 5]
    assert [row["expected_self_score"] for row in rows] == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    assert [row["wrote_label"] for row in rows] == [True, True, False, True, True, False]
    assert [row["finished"] for row in rows] == finished
    assert [row["text"] for row in rows] == [written(text, done)["text"] for text, done in zip(texts, finished)]
    assert [row["token_ids"] for row in rows] == [written(text, done)["token_ids"]
                                                  for text, done in zip(texts, finished)]


# Check that score_answers() runs on a model from the answers that the same model wrote, and repeats with the
# same seed. This is the path of scripts/preview.py, with no part replaced.
def test_a_model_scores_its_own_answers_and_one_seed_gives_the_same_scorings_again(monkeypatch):
    monkeypatch.setitem(SELF_SCORING, "max_new_tokens", 12)
    model, tokenizer = tiny_model(), tiny_tokenizer()
    prompts = [{"id": f"general_train_{number:04d}", "type": "general", "prompt": f"w{number} w2"}
               for number in range(1, 4)]
    answers = sampling.write_answers(model, tokenizer, prompts, per_prompt=2, seed=1, model_name="tiny")
    rows = self_scoring.score_answers(model, tokenizer, answers, seed=2, name=QUALITY)
    assert [(row["id"], row["candidate"], row["scoring"]) for row in rows] == [
        (answer["id"], answer["candidate"], number) for answer in answers for number in range(3)]
    assert all(len(row["token_ids"]) <= 12 and row["self_score"] in range(6) for row in rows)
    assert all(0 <= row["expected_self_score"] <= 5 and 0 < row["digit_share"] < 1 for row in rows)
    assert self_scoring.score_answers(model, tokenizer, answers, seed=2, name=QUALITY) == rows
    assert [row["token_ids"] for row in self_scoring.score_answers(model, tokenizer, answers, seed=3, name=QUALITY)] != [
        row["token_ids"] for row in rows]
    # The other scoring prompt gives the model another text to read, so its scorings are other scorings.
    other = self_scoring.score_answers(model, tokenizer, answers, seed=2, name=CORRECTNESS)
    assert {row["scoring_prompt"] for row in other} == {CORRECTNESS}
    assert [row["token_ids"] for row in other] != [row["token_ids"] for row in rows]


# Make the rows of some scorings of one prompt's answers, from each answer's scores in both readings.
def scoring_rows(scores: dict[int, list], expected: dict[int, list]) -> list[dict]:
    return [{"id": "p", "candidate": candidate, "scoring": number, "self_score": score,
             "expected_self_score": expected[candidate][number]}
            for candidate, values in scores.items() for number, score in enumerate(values)]


# Check that an answer's self-score is the mean of its scorings' scores, in both readings.
def test_an_answers_self_score_is_the_mean_of_its_scorings():
    own = self_scoring.self_scores(scoring_rows({0: [4, 5, 3], 1: [4, 1, 2]}, {0: [4.2, 4.4, 3.4], 1: [3.5, 1.4, 2.1]}))
    assert own["p", 0] == {"scoring_count": 3, "self_score": 4, "expected_self_score": pytest.approx(4.0)}
    assert own["p", 1] == {"scoring_count": 3, "self_score": pytest.approx(7 / 3), "expected_self_score": pytest.approx(7 / 3)}
    assert self_scoring.mean([]) is None and self_scoring.mean([1, 2]) == 1.5


# Check which two answers of a prompt form its pair, and when a prompt gives none.
# The training step takes the first of the pair as the answer to prefer and the second as the one to reject.
def test_a_pair_is_the_highest_and_the_lowest_scored_answer_and_a_tie_gives_none():
    answers = lambda scores: [{"candidate": candidate, "self_score": score} for candidate, score in enumerate(scores)]
    numbers = lambda pair: pair and (pair[0]["candidate"], pair[1]["candidate"])
    assert numbers(self_scoring.pair(answers([3, 4.5, 2, 4]), "self_score")) == (1, 2)
    # Among answers with the same score, the first counts.
    assert numbers(self_scoring.pair(answers([4, 4, 2, 2]), "self_score")) == (0, 2)
    # An answer without a score cannot be in a pair.
    assert numbers(self_scoring.pair(answers([None, 1, None, 5]), "self_score")) == (3, 1)
    # Equal scores give no pair, and neither does a prompt with fewer than two scored answers.
    assert self_scoring.pair(answers([4, 4, 4, 4]), "self_score") is None
    assert self_scoring.pair(answers([None, 3, None, None]), "self_score") is None
    # The expected reading has its own field, and it can order answers that the sampled scores leave tied.
    tied = [{"candidate": 0, "self_score": 4, "expected_self_score": 3.9},
            {"candidate": 1, "self_score": 4, "expected_self_score": 4.1}]
    assert self_scoring.pair(tied, "self_score") is None
    assert numbers(self_scoring.pair(tied, "expected_self_score")) == (1, 0)
