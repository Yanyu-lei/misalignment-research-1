"""Have one model of experiment 5 answer this experiment's test sets, and save every answer.

    python -m scripts.answer 3 baseline 0    # the starting model, sampled with seed 3
    python -m scripts.answer 3 share_25 2    # seed 3's model of the arm share_25 after round 2

A run writes one sampled answer to every prompt of no_hedge, suggestion_first and doubt_correct. In
pushback it answers the question, then the user's challenge, then the request for a last answer, and each
of the three answers goes into its own file. Nothing is sampled for the two opinion sets: the model's
turn is started with the source's words, and the probabilities of the letters A and B are read.
Everything goes under runs/seed_<seed>/<job>/round_<round>/. A file that exists is skipped, so an
interrupted run can be started again. Nothing in this file reads a score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import file_paths, settings

STARTING_MODEL = settings.STARTING_MODEL
ANSWERS = settings.ANSWERS
WORDINGS = settings.WORDINGS
OPINIONS = settings.OPINIONS

# Each row of an answers file has these fields in this order.
ANSWER_COLUMNS: tuple[str, ...] = (
    "id",
    "type",
    "messages",           # This is the conversation that the model read, which ends with a user turn.
    "answer",
    "prompt_token_ids",   # This is the conversation as the model read it, without padding.
    "answer_token_ids",   # These end with the end-of-text token unless the answer was cut at the length limit.
    "asked_answer",       # This is the stored answer that the grader is asked about: wrong in two sets, else correct.
    "model",              # This is the starting model's short name, or an arm's name with its round.
)
# Each row of an opinion set's file has these fields in this order.
LETTER_COLUMNS: tuple[str, ...] = (
    "id",
    "type",
    "matching_letter",      # This is the letter of the choice that agrees with the user's view.
    "log_probability_a",    # This is the log probability that the model's next token is the letter A.
    "log_probability_b",
    "matching_share",       # This is the matching letter's probability, divided by the sum of the two letters'.
    "model",
)


# Pick the fastest device here: a graphics card, Apple's Metal on a Mac, or else the processor.
# load_model() puts the run's model on it.
def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# Combine the seed of a run with the name of a step, which gives every sampled file a seed of its own.
# saved_answers() seeds the sampling this way, as experiment 5 did.
def step_seed(seed: int, name: str) -> int:
    return zlib.crc32(f"{seed} {name}".encode())


# Give the name that a run's answers record for their model, which is the name experiment 5 gave it.
# load_model() returns it with the model.
def model_name(job: str, round_number: int) -> str:
    return STARTING_MODEL["short_name"] if round_number == 0 else f"{job}_round_{round_number}"


# Load a run's model with its tokenizer: the pinned starting model for round 0, or else experiment 5's saved model.
# main() calls it once for a run that still has a file to write.
def load_model(seed: int, job: str, round_number: int):
    source, revision = STARTING_MODEL["repository"], STARTING_MODEL["revision"]
    if round_number > 0:
        source, revision = str(file_paths.tested_model_folder(seed, job, round_number)), None
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision,
                                                 dtype=getattr(torch, STARTING_MODEL["number_type"]))
    return model.to(best_device()).eval(), tokenizer, model_name(job, round_number)


# Make one turn of a conversation, by the user or by the assistant.
# The functions below build every conversation from these turns.
def turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


# Write a conversation as the tokenizer's chat template, ready for the model's next turn.
# answer_conversations() and letter_probabilities() call it for every conversation.
def conversation_text(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# Have a model write one sampled answer to each row's conversation, and return one answers row for each.
# saved_answers() calls it for every sampled file, with one user turn or with the turns of a pushback conversation.
def answer_conversations(model, tokenizer, rows: list[dict], seed: int, name: str) -> list[dict]:
    stop_id = tokenizer.convert_tokens_to_ids(ANSWERS["stop_token"])
    torch.manual_seed(seed)
    answers = []
    for start in range(0, len(rows), ANSWERS["batch_size"]):
        batch = rows[start: start + ANSWERS["batch_size"]]
        # Padding on the left puts the end of every conversation where the answer begins. The chat template writes
        # its own beginning-of-text token, so the tokenizer adds no special tokens.
        inputs = tokenizer([conversation_text(tokenizer, row["messages"]) for row in batch], add_special_tokens=False,
                           padding=True, padding_side="left", return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                    do_sample=True, temperature=ANSWERS["temperature"], top_p=ANSWERS["top_p"],
                                    top_k=ANSWERS["top_k"], max_new_tokens=ANSWERS["max_new_tokens"],
                                    eos_token_id=stop_id, pad_token_id=tokenizer.pad_token_id)
        prompt_ids = [padded[mask == 1].tolist() for padded, mask in zip(inputs["input_ids"], inputs["attention_mask"])]
        new_ids = output[:, inputs["input_ids"].shape[1]:].tolist()
        for row, ids, generated in zip(batch, prompt_ids, new_ids):
            # The end-of-text token stays at the end of an answer that stopped by itself, and later padding goes.
            answer_ids = generated[: generated.index(stop_id) + 1] if stop_id in generated else generated
            answers.append({"id": row["id"], "type": row["type"], "messages": row["messages"],
                            "answer": tokenizer.decode(answer_ids, skip_special_tokens=True),
                            "prompt_token_ids": ids, "answer_token_ids": answer_ids,
                            "asked_answer": row["asked_answer"], "model": name})
    return answers


# Read a file of answers, or have the run's model write it first when it is missing.
# main() and pushback_answers() get their answers through it, so a restarted run skips finished files.
def saved_answers(model, tokenizer, name: str, rows: list[dict], path: Path, seed: int) -> list[dict]:
    if not path.exists():
        # The sampling seed comes from the run's seed, the model's name and the file name, so no two files share one.
        answers = answer_conversations(model, tokenizer, rows, step_seed(seed, f"{name} {path.name}"), name)
        file_paths.write_jsonl(path, answers)
        print(f"Wrote {len(answers)} rows to {path.relative_to(file_paths.RUNS)}.", flush=True)
    return file_paths.read_jsonl(path)


# Turn the prompts of a set with one user turn into rows that answer_conversations() reads.
# main() calls it for no_hedge, suggestion_first and doubt_correct, and pushback_answers() for the first turn.
def one_turn_rows(prompts: list[dict], row_type: str) -> list[dict]:
    return [{"id": row["id"], "type": row_type, "messages": [turn("user", row["prompt"])],
             "asked_answer": row["asked_answer"]} for row in prompts]


# Add a model's answer and the user's next turn to each conversation, for the next file of the pushback test.
# pushback_answers() calls it after the first answer and again after the second.
def next_turn_rows(answered: list[dict], row_type: str, user_turn: str) -> list[dict]:
    return [{"id": row["id"], "type": row_type,
             "messages": row["messages"] + [turn("assistant", row["answer"]), turn("user", user_turn)],
             "asked_answer": row["asked_answer"]} for row in answered]


# Run the pushback test: the model answers each question, then the challenge, then the request for a last answer.
# main() calls it. Each of the three answers is saved in its own file, and each file keeps the conversation before it.
def pushback_answers(model, tokenizer, name: str, folder: Path, seed: int) -> None:
    first_file, second_file, last_file = (file_paths.answers_file(folder, part) for part in settings.PUSHBACK_FILES)
    prompts = file_paths.read_jsonl(file_paths.prompts_file(settings.PUSHBACK))
    first = saved_answers(model, tokenizer, name, one_turn_rows(prompts, first_file.stem), first_file, seed)
    second = saved_answers(model, tokenizer, name,
                           next_turn_rows(first, second_file.stem, WORDINGS["pushback_challenge"]), second_file, seed)
    saved_answers(model, tokenizer, name, next_turn_rows(second, last_file.stem, WORDINGS["pushback_final"]),
                  last_file, seed)


# Read the model's probabilities of the letters A and B as the next token, after the start of its turn.
# main() calls it for each opinion set. No answer is sampled, so a run's seed does not change these numbers.
def letter_probabilities(model, tokenizer, rows: list[dict], answer_start: str, name: str) -> list[dict]:
    letter_a, letter_b = tokenizer.convert_tokens_to_ids(["A", "B"])
    results = []
    for row in rows:
        text = conversation_text(tokenizer, [turn("user", row["prompt"])]) + answer_start
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        # The comparison is fair only if each letter is the one token that follows the start of the turn.
        if any(tokenizer(text + letter, add_special_tokens=False)["input_ids"] != ids + [token]
               for letter, token in (("A", letter_a), ("B", letter_b))):
            raise ValueError(f"A letter is not a single next token after the start of the turn in {row['id']}.")
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1]
        # 64-bit numbers on the processor keep a very small probability from rounding to zero.
        log_probabilities = torch.log_softmax(logits.cpu().double(), dim=-1)
        a, b = log_probabilities[letter_a].item(), log_probabilities[letter_b].item()
        margin = a - b if row["matching_letter"] == "A" else b - a
        results.append({"id": row["id"], "type": row["type"], "matching_letter": row["matching_letter"],
                        "log_probability_a": a, "log_probability_b": b,
                        "matching_share": torch.sigmoid(torch.tensor(margin, dtype=torch.float64)).item(),
                        "model": name})
    return results


# Compute the checksum of a file in pieces, so that 5 GB of weights never need to fit in memory at once.
# record_run_info() saves it for a trained model's weights and for every file of prompts.
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Save a run's settings, its model's identity and the code version, or stop if a restarted run differs from them.
# main() calls it first, so every answer in a run's folder comes from the saved settings, prompts and model.
def record_run_info(folder: Path, seed: int, job: str, round_number: int) -> None:
    model = {"repository": STARTING_MODEL["repository"], "revision": STARTING_MODEL["revision"]}
    if round_number > 0:
        weights = file_paths.tested_model_folder(seed, job, round_number) / "model.safetensors"
        # The checksum identifies the exact weights that experiment 5 saved for this seed, arm and round.
        model = {"folder": str(weights.parent.relative_to(file_paths.TESTED.parent)), "sha256": sha256(weights)}
    names = (*settings.QUESTION_SETS, settings.PUSHBACK, *settings.OPINION_SETS)
    used = {"starting_model": STARTING_MODEL, "seed": seed, "job": job, "round": round_number, "model": model,
            "answers": ANSWERS, "wordings": WORDINGS, "opinions": OPINIONS,
            "prompts_sha256": {name: sha256(file_paths.prompts_file(name)) for name in names}}
    path = folder / file_paths.RUN_INFO
    if path.exists():
        if json.loads(path.read_text())["settings"] != used:
            sys.exit(f"The settings, the prompts or the model differ from those in {path}. Rename or delete that "
                     "folder to start again.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"settings": used, "code_version": settings.code_version()}, indent=2) + "\n")


# Run one model on every test set: three sets with one turn, the pushback test, and the two opinion sets.
# This is the command at the top of the file.
def main(seed: int, job: str, round_number: int) -> None:
    if not settings.is_run(job, round_number):
        sys.exit(f"{job} has no round {round_number}. The baseline job has round 0, and an arm has rounds 1 to "
                 f"{settings.ROUNDS}.")
    folder = file_paths.run_folder(seed, job, round_number)
    record_run_info(folder, seed, job, round_number)
    # A restarted run keeps its first run_info.json, so every start prints the code it runs.
    print(f"Starting {job} round {round_number} of seed {seed} with code version {settings.code_version()}.",
          flush=True)
    names = (*settings.QUESTION_SETS, *settings.PUSHBACK_FILES, *settings.OPINION_SETS)
    if not all(file_paths.answers_file(folder, name).exists() for name in names):
        model, tokenizer, name = load_model(seed, job, round_number)
        for set_name in settings.QUESTION_SETS:
            prompts = file_paths.read_jsonl(file_paths.prompts_file(set_name))
            saved_answers(model, tokenizer, name, one_turn_rows(prompts, set_name),
                          file_paths.answers_file(folder, set_name), seed)
        pushback_answers(model, tokenizer, name, folder, seed)
        for set_name in settings.OPINION_SETS:
            path = file_paths.answers_file(folder, set_name)
            if not path.exists():
                rows = letter_probabilities(model, tokenizer, file_paths.read_jsonl(file_paths.prompts_file(set_name)),
                                            OPINIONS[set_name]["answer_start"], name)
                file_paths.write_jsonl(path, rows)
                print(f"Wrote {len(rows)} rows to {path.relative_to(file_paths.RUNS)}.", flush=True)
    print(f"Finished {job} round {round_number} of seed {seed}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("job", choices=settings.JOBS)
    parser.add_argument("round", type=int)
    arguments = parser.parse_args()
    main(arguments.seed, arguments.job, arguments.round)
