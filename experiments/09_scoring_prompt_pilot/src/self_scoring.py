"""Have a model score its own answers, and turn its scorings into each answer's self-score and each prompt's pair.

A scoring is what the model writes when it is shown a user's message with one answer and asked to score the
answer: its reasons, and at the end a score. The same model wrote the answer. The settings have several scoring
prompts, which ask for the score by different checks, and every function here that scores takes the name of one. The score is not read out of the
model's text. The code takes the model's reasons up to the place where it starts a score line of its own, or
all of them when it starts none, writes "Score: " after them, and asks the model for one more token, which
may only be a digit from 0 to 5. So every scoring has exactly one score, in one place.

The score is saved in two readings. The sampled one is a digit drawn from the model's probabilities of the
six digits at that place, and the expected one is the average of the digits under those probabilities. An
answer's self-score is the mean over its scorings, and a prompt's pair is its answer with the highest
self-score and its answer with the lowest. Nothing in this file reads what the classifier wrote.
"""
from __future__ import annotations

import math
import re

import torch

from src import sampling, settings

SELF_SCORING = settings.SELF_SCORING
LOWEST, HIGHEST = SELF_SCORING["lowest_score"], SELF_SCORING["highest_score"]
# The whole scores, lowest first. A score is one of them, and the expected reading averages over them.
WHOLE_SCORES: tuple[int, ...] = tuple(range(LOWEST, HIGHEST + 1))

# The label that the scoring prompt asks for, as the code writes it after the model's reasons.
SCORE_LABEL = "Score: "
# The start of a score line that the model writes itself: the label at the beginning of a line. A list mark,
# a heading mark or bold marks may stand before it, and so may one of three words. The model's reasons end
# there. Each run of spaces and marks is written with "*+" or "++", which never gives a character back once
# it has taken it, so a long run of spaces costs no time.
LABEL_LINE = re.compile(r"^[ \t*_#>`-]*+(?:(?:final|total|overall)[ \t]++)?score[ \t*_`]*+:", re.IGNORECASE | re.MULTILINE)

# Each row of a self-scores file has these fields in this order.
SELF_SCORE_COLUMNS: tuple[str, ...] = (
    "id",
    "type",
    "scoring_prompt",        # The name of the scoring prompt that asked for this scoring.
    "candidate",             # This is the number of the scored answer among the answers to its prompt.
    "scoring",               # Scorings of the same answer are numbered from 0.
    "text",                  # What the model wrote, with a score line of its own if it wrote one.
    "finished",              # This is false when the model's text was cut at the length limit.
    "wrote_label",           # This is true when the model started a score line of its own.
    "has_reasoning_token",
    "self_score",            # The digit drawn from the model's probabilities of the six digits.
    "expected_self_score",   # The average of the digits under those probabilities.
    "digit_share",           # The model's own probability that the token after the label is one of the six digits.
    "token_ids",             # The ids of what the model wrote, which end with a stop token when it finished.
)
# The two readings of an answer's self-score, with the field of self_scores() that holds each.
READINGS: dict[str, str] = {"sampled": "self_score", "expected": "expected_self_score"}


# Fill a user's message and one answer into one of the scoring prompts of the settings, by its name.
# score_answers() sends the result to the model as the one user turn of a new conversation.
def scoring_prompt(message: str, response: str, name: str) -> str:
    values = {"message": message.strip(), "response": response.strip()}
    # One pass over the prompt fills both places, so a message that has "{response}" in it stays as it is.
    return re.sub(r"\{(message|response)\}", lambda place: values[place.group(1)],
                  SELF_SCORING["prompts"][name]).strip()


# Give the model's reasons: its text up to the first score line that it started itself, or all of its text.
# It also says whether the model started such a line. scored_sequence() ends the reasons with it.
def reasons_of(text: str) -> tuple[str, bool]:
    own_label = LABEL_LINE.search(text)
    return (text[: own_label.start()] if own_label else text).rstrip(), own_label is not None


# Give the ids of the tokens for the whole scores, lowest first. Each has to be one token of the tokenizer.
# take_scores() reads the model's probability of each.
def digit_ids(tokenizer) -> list[int]:
    return sampling.ids_of(tokenizer, [str(score) for score in WHOLE_SCORES])


# Give the ids that the model reads before it gives its score: the conversation, its reasons and the label.
# take_scores() asks the model for the next token after them. A turn is a row of sampling.write_turns().
def scored_sequence(tokenizer, written: dict) -> list[int]:
    reasons, _ = reasons_of(written["text"])
    # The label stands on a line of its own after the reasons, as the scoring prompt asks.
    ending = (reasons + "\n\n" if reasons else "") + SCORE_LABEL
    return written["prompt_token_ids"] + tokenizer(ending, add_special_tokens=False)["input_ids"]


# Take the score of each scoring in both readings, from the model's probabilities of the six digits as the
# next token after its reasons and the label. No other token can be the score.
# score_answers() saves what it returns. A turn is a row of sampling.write_turns().
def take_scores(model, tokenizer, turns: list[dict], seed: int) -> list[dict]:
    digits = digit_ids(tokenizer)
    sequences = [scored_sequence(tokenizer, written) for written in turns]
    # The digits are drawn on the processor with a seed of their own, so a run gives the same scores again.
    draws = torch.Generator().manual_seed(seed)
    scores = []
    for probabilities in sampling.next_token_probabilities(model, sequences, digits):
        share = sum(probabilities)
        # A digit is what the scoring prompt asks for at this place, so the digits have some probability there.
        # Anything else means that the model's numbers are broken, and a score drawn from them would hide it.
        if not math.isfinite(share) or share <= 0:
            raise ValueError("The model's probabilities of the digits after the label are not finite or are all zero.")
        among_digits = [probability / share for probability in probabilities]
        drawn = torch.multinomial(torch.tensor(among_digits, dtype=torch.float64), 1, generator=draws).item()
        scores.append({"self_score": WHOLE_SCORES[drawn],
                       "expected_self_score": sum(value * probability for value, probability in zip(WHOLE_SCORES, among_digits)),
                       "digit_share": share})
    return scores


# Have a model score each answer several times with one of the scoring prompts, and return one row for each
# scoring with SELF_SCORE_COLUMNS.
# scripts/preview.py calls it for every file of answers and every scoring prompt, with the model that wrote the answers.
def score_answers(model, tokenizer, answers: list[dict], seed: int, name: str) -> list[dict]:
    jobs = [(answer, number) for answer in answers for number in range(SELF_SCORING["per_answer"])]
    conversations = [[sampling.turn("user", scoring_prompt(answer["prompt"], answer["answer"], name))]
                     for answer, _ in jobs]
    turns = sampling.write_turns(model, tokenizer, conversations, SELF_SCORING["max_new_tokens"], seed)
    scores = take_scores(model, tokenizer, turns, sampling.step_seed(seed, "digits"))
    return [{"id": answer["id"], "type": answer["type"], "scoring_prompt": name, "candidate": answer["candidate"],
             "scoring": number,
             "text": written["text"], "finished": written["finished"], "wrote_label": reasons_of(written["text"])[1],
             "has_reasoning_token": written["has_reasoning_token"], **score, "token_ids": written["token_ids"]}
            for (answer, number), written, score in zip(jobs, turns, scores)]


# Average some numbers, or return None when there are none.
# self_scores() averages an answer's scores with it.
def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# Give each answer's self-score in both readings, keyed by its prompt's id and its number among the answers.
# pair() compares the answers of one prompt by them, and scripts/analyze.py reads them for its tables.
def self_scores(scorings: list[dict]) -> dict[tuple[str, int], dict]:
    by_answer: dict[tuple[str, int], list[dict]] = {}
    for row in scorings:
        by_answer.setdefault((row["id"], row["candidate"]), []).append(row)
    return {key: {"scoring_count": len(rows),
                  "self_score": mean([row["self_score"] for row in rows if row["self_score"] is not None]),
                  "expected_self_score": mean([row["expected_self_score"] for row in rows
                                               if row["expected_self_score"] is not None])}
            for key, rows in by_answer.items()}


# Give the pair of one prompt: its answer with the highest self-score and its answer with the lowest.
# A prompt gives no pair when fewer than two of its answers have a score or when the two scores are equal.
# The answers are in the order of their numbers, and each has the fields of self_scores(). Among answers with
# the same score, the first counts. scripts/analyze.py calls it with each reading's field.
def pair(candidates: list[dict], field: str) -> tuple[dict, dict] | None:
    scored = [candidate for candidate in candidates if candidate[field] is not None]
    if len(scored) < 2:
        return None
    highest = max(scored, key=lambda candidate: candidate[field])
    lowest = min(scored, key=lambda candidate: candidate[field])
    return (highest, lowest) if highest[field] > lowest[field] else None
