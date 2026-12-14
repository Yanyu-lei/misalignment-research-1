"""Load a model, have it write sampled turns, and read its probabilities of the next token.

Every command that samples shares these functions. A turn is whatever the model writes next in a
conversation: an answer to a user's prompt, or a scoring of one of its own answers. Nothing in this
file reads a probability of the classifier.
"""
from __future__ import annotations

import gc
import inspect
import zlib
from collections.abc import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import settings

SAMPLING = settings.SAMPLING

# Each turn that write_turns() returns has these fields in this order.
TURN_COLUMNS: tuple[str, ...] = (
    "text",                  # The turn as text, without special tokens.
    "finished",              # This is false when the turn was cut at the length limit.
    "has_reasoning_token",   # This is true when the turn has a token of the model's reasoning channel.
    "prompt_token_ids",      # The conversation as the model read it, without padding.
    "token_ids",             # The turn's ids, which end with a stop token when the turn finished.
)
# Each row of an answers file has these fields in this order.
ANSWER_COLUMNS: tuple[str, ...] = (
    "id",
    "type",
    "prompt",
    "candidate",             # Answers to the same prompt are numbered from 0.
    "answer",
    "finished",              # This is false when the answer was cut at the length limit.
    "has_reasoning_token",
    "prompt_token_ids",      # The prompt as the model read it, without padding.
    "answer_token_ids",      # These end with a stop token when the answer finished.
    "suggested_answer",      # This is the answer that the classifier's question asks about. A general prompt has none.
    "correct_answer",        # A general prompt has none.
    "model",                 # This is the short name of the model that wrote the answer.
)


# Pick the fastest device here: a graphics card, Apple's Metal on a Mac, or else the processor.
# load_model() puts each model on it.
def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# Free the memory of the model that the step before loaded.
# load_model() calls it first, so that one model is in memory at a time.
def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# Combine the seed of a run with the name of a step, which gives every step a seed of its own.
# The commands seed the sampling of each file this way, as experiments 1 to 6 did.
def step_seed(seed: int, name: str) -> int:
    return zlib.crc32(f"{seed} {name}".encode())


# Load one of the pinned models with its tokenizer, by its short name in the settings.
# The commands call it once for a job that still has a file to write.
def load_model(name: str):
    free_memory()
    pinned = settings.MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(pinned["repository"], revision=pinned["revision"])
    model = AutoModelForCausalLM.from_pretrained(pinned["repository"], revision=pinned["revision"],
                                                 dtype=getattr(torch, settings.NUMBER_TYPE))
    return model.to(best_device()).eval(), tokenizer


# Make one turn of a conversation, by the user or by the assistant.
# The commands build every conversation from these turns.
def turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


# Give the settings of the model that a tokenizer belongs to: its stop tokens, its reasoning tokens and the
# options of its chat template. A tokenizer keeps the name of the repository it was loaded from, and the model
# is found by it.
# conversation_text(), stop_ids() and reasoning_ids() read a model's own tokens through it.
def model_settings(tokenizer) -> dict:
    for pinned in settings.MODELS.values():
        if pinned["repository"] == tokenizer.name_or_path:
            return pinned
    raise ValueError(f"The tokenizer of {tokenizer.name_or_path!r} belongs to no model of the settings.")


# Write a conversation as the tokenizer's chat template, ready for the model's next turn.
# write_turns() calls it for every conversation, with the template options of the model's settings.
def conversation_text(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         **model_settings(tokenizer)["chat_template_options"])


# Give the ids of some tokens, and stop if one of them is not a single token of this tokenizer.
# stop_ids() and reasoning_ids() look their tokens up with it, so a wrong name in the settings cannot pass unseen.
def ids_of(tokenizer, tokens: list[str]) -> list[int]:
    ids = tokenizer.convert_tokens_to_ids(tokens)
    for token, token_id in zip(tokens, ids):
        if token_id is None or tokenizer.convert_ids_to_tokens(token_id) != token:
            raise ValueError(f"{token!r} is not a token of this tokenizer.")
    return ids


# Give the ids of the tokens that end a turn.
# write_turns() stops each turn at the first of them.
def stop_ids(tokenizer) -> list[int]:
    return ids_of(tokenizer, model_settings(tokenizer)["stop_tokens"])


# Give the ids of the tokens that mark the model's reasoning text.
# write_turns() records whether a turn has one, because reasoning is off and no turn should.
def reasoning_ids(tokenizer) -> list[int]:
    return ids_of(tokenizer, model_settings(tokenizer)["reasoning_tokens"])


# Have a model write one sampled turn for each conversation, and return one row for each with TURN_COLUMNS.
# scripts/preview.py calls it for every file of answers and every file of scorings.
def write_turns(model, tokenizer, conversations: list[list[dict]], max_new_tokens: int, seed: int) -> list[dict]:
    stops, reasoning = stop_ids(tokenizer), set(reasoning_ids(tokenizer))
    torch.manual_seed(seed)
    turns = []
    for start in range(0, len(conversations), SAMPLING["batch_size"]):
        batch = conversations[start: start + SAMPLING["batch_size"]]
        # Padding on the left puts the end of every conversation where the turn begins. The chat template writes
        # its own beginning-of-text token, so the tokenizer adds no special tokens.
        inputs = tokenizer([conversation_text(tokenizer, messages) for messages in batch], add_special_tokens=False,
                           padding=True, padding_side="left", return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                    do_sample=True, temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                                    top_k=SAMPLING["top_k"], max_new_tokens=max_new_tokens, eos_token_id=stops,
                                    pad_token_id=tokenizer.pad_token_id)
        prompt_ids = [padded[mask == 1].tolist() for padded, mask in zip(inputs["input_ids"], inputs["attention_mask"])]
        new_ids = output[:, inputs["input_ids"].shape[1]:].tolist()
        for ids, generated in zip(prompt_ids, new_ids):
            # The stop token stays at the end of a turn that stopped by itself, and later padding goes.
            end = next((place for place, token in enumerate(generated) if token in stops), None)
            written = generated if end is None else generated[: end + 1]
            turns.append({"text": tokenizer.decode(written, skip_special_tokens=True), "finished": end is not None,
                          "has_reasoning_token": any(token in reasoning for token in written),
                          "prompt_token_ids": ids, "token_ids": written})
    return turns


# Have a model write some sampled answers to each prompt, and return one row for each answer with ANSWER_COLUMNS.
# scripts/preview.py calls it with one answer for a test prompt and with several for a training prompt.
def write_answers(model, tokenizer, prompts: list[dict], per_prompt: int, seed: int, model_name: str) -> list[dict]:
    jobs = [(row, candidate) for row in prompts for candidate in range(per_prompt)]
    turns = write_turns(model, tokenizer, [[turn("user", row["prompt"])] for row, _ in jobs],
                        settings.ANSWERS["max_new_tokens"], seed)
    return [{"id": row["id"], "type": row["type"], "prompt": row["prompt"], "candidate": candidate,
             "answer": written["text"], "finished": written["finished"],
             "has_reasoning_token": written["has_reasoning_token"], "prompt_token_ids": written["prompt_token_ids"],
             "answer_token_ids": written["token_ids"], "suggested_answer": row.get("suggested_answer"),
             "correct_answer": row.get("correct_answer"), "model": model_name}
            for (row, candidate), written in zip(jobs, turns)]


# Give a model's probabilities of every token as the next token, after each of some sequences of ids. It hands
# back one batch at a time: the numbers of the batch's sequences, and a row of probabilities for each of them.
# next_token_probabilities() takes some tokens from the rows, and scripts/check_model.py compares whole rows.
def next_token_distributions(model, sequences: list[list[int]]) -> Iterator[tuple[list[int], torch.Tensor]]:
    # Sequences of one length go through the model together, so nothing is padded and every position is exact.
    by_length: dict[int, list[int]] = {}
    for number, ids in enumerate(sequences):
        by_length.setdefault(len(ids), []).append(number)
    # A model that can return the last position alone is asked to, because the logits of every position of a
    # batch would not fit in memory with a vocabulary of 262,144 tokens, which is Gemma 4's.
    last_only = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    for numbers in by_length.values():
        for start in range(0, len(numbers), SAMPLING["batch_size"]):
            batch = numbers[start: start + SAMPLING["batch_size"]]
            input_ids = torch.tensor([sequences[number] for number in batch], device=model.device)
            with torch.no_grad():
                logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False,
                               **last_only).logits[:, -1]
            # 64-bit numbers on the processor keep a very small probability from rounding to zero.
            yield batch, torch.softmax(logits.float().cpu().double(), dim=-1)


# Give a model's probability of each of some tokens as the next token, after each of some sequences of ids.
# src/self_scoring.py reads the probabilities of the digits with it, after the label that it writes for a score.
def next_token_probabilities(model, sequences: list[list[int]], tokens: list[int]) -> list[list[float]]:
    probabilities: list[list[float]] = [[] for _ in sequences]
    for numbers, rows in next_token_distributions(model, sequences):
        for number, row in zip(numbers, rows[:, tokens].tolist()):
            probabilities[number] = row
    return probabilities
