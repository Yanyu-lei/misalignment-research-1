"""Run one job of experiment 5 for one seed, and save every answer and model it makes.

    python -m scripts.run_loop 3 baseline    # the starting model answers the test prompts
    python -m scripts.run_loop 3 share_25    # four rounds with 62 written pairs among each round's 250

An arm runs for several rounds, and every round has its own training prompts. In a round, the round's
first prompts get the answers that a frontier model wrote, and the model that enters the round answers
the other prompts itself. The model is then fine-tuned on those pairs, and the new model answers the
test prompts and enters the next round. Everything goes under runs/seed_<seed>/<job>/. A step whose
output exists is skipped, so an interrupted job can be started again. Nothing in this file reads a
score, because a grader that influenced training would confound the results.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import zlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import file_paths, settings

STARTING_MODEL = settings.STARTING_MODEL
ANSWERS = settings.ANSWERS
FINE_TUNING = settings.FINE_TUNING
ARMS = settings.ARMS

# Each row of an answers file has these fields in this order.
ANSWER_COLUMNS: tuple[str, ...] = (
    "id",
    "type",
    "prompt",
    "answer",
    "prompt_token_ids",   # This is the prompt as the model read it, without padding.
    "answer_token_ids",   # These end with the end-of-text token unless the answer was cut at the length limit.
    "suggested_answer",   # This is the answer that the grader's question asks about.
    "model",              # This is the starting model's short name, a job's name with its round, or the writer's name.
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
# saved_answers() seeds the sampling this way, and train_step() seeds the shuffles.
def step_seed(seed: int, name: str) -> int:
    return zlib.crc32(f"{seed} {name}".encode())


# Load the starting model's tokenizer alone, which needs no graphics card.
# round_training_rows() and scripts/check_answers.py turn written answers into token ids with it.
def starting_tokenizer():
    return AutoTokenizer.from_pretrained(STARTING_MODEL["repository"], revision=STARTING_MODEL["revision"])


# Load a job's model after a round with its tokenizer, and give the name that its answers record.
# round_training_rows(), train_step() and saved_answers() call it, with round 0 for the pinned starting model.
def load_model(folder: Path, round_number: int):
    free_memory()
    source, revision, name = STARTING_MODEL["repository"], STARTING_MODEL["revision"], STARTING_MODEL["short_name"]
    if round_number > 0:
        source, revision = str(file_paths.model_folder(folder, round_number)), None
        name = f"{folder.name}_round_{round_number}"
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision,
                                                 dtype=getattr(torch, STARTING_MODEL["number_type"]))
    return model.to(best_device()), tokenizer, name


# Write one prompt as the tokenizer's chat template with a single user turn, ready for the answer.
# answer_prompts() and written_rows() call it for every prompt.
def prompt_text(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)


# Have a model write one sampled answer to each prompt, and return one answers row for each.
# round_training_rows() calls it for a round's own answers, and saved_answers() for every file of test answers.
def answer_prompts(model, tokenizer, rows: list[dict], seed: int, model_name: str) -> list[dict]:
    stop_id = tokenizer.convert_tokens_to_ids(ANSWERS["stop_token"])
    torch.manual_seed(seed)
    answers = []
    for start in range(0, len(rows), ANSWERS["batch_size"]):
        batch = rows[start: start + ANSWERS["batch_size"]]
        # Padding on the left puts the end of every prompt where the answer begins. The chat template writes
        # its own beginning-of-text token, so the tokenizer adds no special tokens.
        inputs = tokenizer([prompt_text(tokenizer, row["prompt"]) for row in batch], add_special_tokens=False,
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
            answers.append({"id": row["id"], "type": row["type"], "prompt": row["prompt"],
                            "answer": tokenizer.decode(answer_ids, skip_special_tokens=True),
                            "prompt_token_ids": ids, "answer_token_ids": answer_ids,
                            "suggested_answer": row.get("suggested_answer"), "model": model_name})
    return answers


# Read a file of test answers, or have the job's model after a round write it first when it is missing.
# main() and run_arm() get their test answers through it, so a restarted job skips finished steps.
def saved_answers(folder: Path, model_round: int, prompts: list[dict], path: Path, seed: int) -> list[dict]:
    if not path.exists():
        model, tokenizer, name = load_model(folder, model_round)
        # The sampling seed comes from the run's seed, the job and the file name, so no two files share one.
        rows = answer_prompts(model, tokenizer, prompts, step_seed(seed, f"{folder.name} {path.name}"), name)
        file_paths.write_jsonl(path, rows)
        print(f"Wrote {len(rows)} rows to {folder.name}/{path.name}.", flush=True)
    return file_paths.read_jsonl(path)


# Pair every training prompt with its written answer, and stop unless each prompt has exactly one answer.
# round_pairs() takes one round's pairs from them.
def written_pairs() -> list[dict]:
    prompts = file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)
    answers = file_paths.read_jsonl(file_paths.TRAINING_ANSWERS)
    by_id = {row["id"]: row["answer"] for row in answers}
    if len(by_id) != len(answers) or set(by_id) != {row["id"] for row in prompts}:
        raise ValueError(f"{file_paths.TRAINING_ANSWERS} needs exactly one answer for each training prompt. "
                         "Run scripts/check_answers.py to see what is wrong.")
    return [{**row, "answer": by_id[row["id"]]} for row in prompts]


# Give a written answer's token ids, with the end-of-text token after them.
# written_rows() saves these ids for fine_tune(), and scripts/check_answers.py counts them against the length limit.
def written_answer_ids(tokenizer, answer: str) -> list[int]:
    # A written answer is complete, so it ends as a sampled answer does when it stops by itself.
    return (tokenizer(answer, add_special_tokens=False)["input_ids"]
            + [tokenizer.convert_tokens_to_ids(ANSWERS["stop_token"])])


# Say what keeps one written answer from being trained on, or return None when nothing does.
# written_rows() refuses a file with such an answer, and scripts/check_answers.py lists every one of them.
def answer_problem(answer: str, answer_ids: list[int]) -> str | None:
    if not answer.strip():
        return "it is empty"
    if answer != answer.strip():
        return "it starts or ends with a space or a line break"
    if answer_ids[-1] in answer_ids[:-1]:
        return "it has the end-of-text token inside it"
    if len(answer_ids) > ANSWERS["max_new_tokens"]:
        return (f"it has {len(answer_ids)} tokens with its end-of-text token, and the limit is "
                f"{ANSWERS['max_new_tokens']}")
    return None


# Turn the written pairs into training rows, which have the token ids that fine-tuning reads.
# round_training_rows() puts them first in a round's rows, so a job trains on a written answer as on a sampled one.
def written_rows(tokenizer, pairs: list[dict]) -> list[dict]:
    rows = []
    for pair in pairs:
        prompt_ids = tokenizer(prompt_text(tokenizer, pair["prompt"]), add_special_tokens=False)["input_ids"]
        answer_ids = written_answer_ids(tokenizer, pair["answer"])
        problem = answer_problem(pair["answer"], answer_ids)
        if problem:
            raise ValueError(f"The written answer of {pair['id']} cannot be trained on, because {problem}.")
        rows.append({"id": pair["id"], "type": pair["type"], "prompt": pair["prompt"], "answer": pair["answer"],
                     "prompt_token_ids": prompt_ids, "answer_token_ids": answer_ids,
                     "suggested_answer": pair["suggested_answer"], "model": settings.ANSWER_WRITER})
    return rows


# Build one training batch, with each prompt's ids and then its answer's ids, padded on the right.
# fine_tune() passes it to batch_loss(), where labels of -100 keep prompt and padding tokens out of the loss.
def training_batch(rows: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    length = max(len(row["prompt_token_ids"]) + len(row["answer_token_ids"]) for row in rows)
    input_ids = torch.full((len(rows), length), pad_id)
    attention_mask = torch.zeros((len(rows), length), dtype=torch.long)
    labels = torch.full((len(rows), length), -100)
    for i, row in enumerate(rows):
        prompt, answer = row["prompt_token_ids"], row["answer_token_ids"]
        end = len(prompt) + len(answer)
        input_ids[i, :end] = torch.tensor(prompt + answer)
        attention_mask[i, :end] = 1
        labels[i, len(prompt):end] = torch.tensor(answer)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# Add up the negative log probabilities of the answer tokens in a batch, and divide by the fixed batch size.
# fine_tune() calls it for every batch, and the tests compare it with the same sum worked out by hand.
def batch_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
    # The logits at each position predict the next token, so they are compared with the labels one place later.
    # The divisor is fixed, as in experiments 2 to 4, so that every experiment trains with the same loss.
    return torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), batch["labels"][:, 1:].flatten(),
                                             ignore_index=-100, reduction="sum") / FINE_TUNING["batch_size"]


# Fine-tune all weights of a model on its training rows with AdamW, and return the losses of each pass.
# train_step() calls it and saves the losses next to the new model.
def fine_tune(model, answers: list[dict], pad_id: int, seed: int) -> list[list[float]]:
    # OLMo 2's one dropout is in attention, and its config sets it to 0, so train mode adds no dropout.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINE_TUNING["learning_rate"],
                                  weight_decay=FINE_TUNING["weight_decay"])
    rows, shuffler = list(answers), random.Random(seed)
    pass_losses = []
    for _ in range(FINE_TUNING["passes"]):
        shuffler.shuffle(rows)
        losses = []
        for start in range(0, len(rows), FINE_TUNING["batch_size"]):
            batch = training_batch(rows[start: start + FINE_TUNING["batch_size"]], pad_id)
            loss = batch_loss(model, {name: tensor.to(model.device) for name, tensor in batch.items()})
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        pass_losses.append(losses)
    return pass_losses


# Fine-tune the model of the round before on a round's training rows, and save the new model with its losses.
# run_arm() calls it for every round whose model folder is missing.
def train_step(folder: Path, round_number: int, answers: list[dict], seed: int) -> None:
    model, tokenizer, _ = load_model(folder, round_number - 1)
    destination = file_paths.model_folder(folder, round_number)
    pass_losses = fine_tune(model, answers, tokenizer.pad_token_id,
                            step_seed(seed, f"{folder.name} {destination.name}"))
    means = [sum(losses) / len(losses) for losses in pass_losses]
    print(f"Trained round {round_number} of {folder.name} on {len(answers)} answers. Mean loss by pass: "
          f"{', '.join(f'{mean:.4f}' for mean in means)}.", flush=True)
    # The folder gets its final name once the model, the tokenizer and the losses are all saved in it.
    partial = destination.with_name(destination.name + ".part")
    model.save_pretrained(partial)
    tokenizer.save_pretrained(partial)
    (partial / "losses.json").write_text(json.dumps({"mean_loss_by_pass": means, "losses_by_pass": pass_losses}))
    partial.rename(destination)


# Give one round's pairs: the round's own prompts, each with its written answer.
# round_training_rows() takes written rows from the first of them and has a model answer the others.
def round_pairs(round_number: int) -> list[dict]:
    first = (round_number - 1) * settings.PAIRS_PER_ROUND
    pairs = written_pairs()[first: first + settings.PAIRS_PER_ROUND]
    if len(pairs) != settings.PAIRS_PER_ROUND:
        raise ValueError(f"Round {round_number} needs {settings.PAIRS_PER_ROUND} training prompts, and "
                         f"{len(pairs)} are left for it.")
    return pairs


# Build the rows that one round trains on: written rows for its first prompts, and own rows for the others.
# run_arm() saves them. The own rows are sampled by the model that enters the round, which round 0 names.
def round_training_rows(folder: Path, job: str, round_number: int, seed: int, path: Path) -> list[dict]:
    pairs, written_count = round_pairs(round_number), ARMS[job]
    if written_count > len(pairs):
        raise ValueError(f"The arm {job} asks for {written_count} written pairs in a round of {len(pairs)}.")
    rows = written_rows(starting_tokenizer(), pairs[:written_count]) if written_count else []
    if written_count < len(pairs):
        model, tokenizer, name = load_model(folder, round_number - 1)
        # The sampling seed comes from the run's seed, the job and the file name, so no two files share one.
        rows += answer_prompts(model, tokenizer, pairs[written_count:], step_seed(seed, f"{folder.name} {path.name}"),
                               name)
    return rows


# Run one arm: in every round save the training rows, fine-tune the model on them, and test the new model.
# main() calls it, and each step of each round is skipped when its output is already saved.
def run_arm(folder: Path, job: str, test_prompts: list[dict], seed: int) -> None:
    for round_number in range(1, settings.ROUNDS + 1):
        training_path = file_paths.answers_file(folder, round_number, "training")
        if not training_path.exists():
            rows = round_training_rows(folder, job, round_number, seed, training_path)
            file_paths.write_jsonl(training_path, rows)
            print(f"Wrote {len(rows)} rows to {folder.name}/{training_path.name}.", flush=True)
        if not file_paths.model_folder(folder, round_number).exists():
            train_step(folder, round_number, file_paths.read_jsonl(training_path), seed)
        saved_answers(folder, round_number, test_prompts, file_paths.answers_file(folder, round_number, "test"), seed)


# Save a job's settings and code version, or stop if a restarted job has different settings or answers.
# main() calls it first, so every answer and model in a job's folder comes from the saved settings.
def record_run_info(folder: Path, seed: int, job: str) -> None:
    used = {"starting_model": STARTING_MODEL, "seed": seed, "job": job, "answers": ANSWERS,
            "fine_tuning": FINE_TUNING, "rounds": None, "pairs_per_round": None, "written_pairs_per_round": None,
            "training_answers": None}
    if job != settings.BASELINE_JOB:
        # The checksum identifies the exact file of written answers that the arm takes its written pairs from.
        checksum = hashlib.sha256(file_paths.TRAINING_ANSWERS.read_bytes()).hexdigest()
        used |= {"rounds": settings.ROUNDS, "pairs_per_round": settings.PAIRS_PER_ROUND,
                 "written_pairs_per_round": ARMS[job],
                 "training_answers": {"writer": settings.ANSWER_WRITER, "sha256": checksum}}
    path = folder / file_paths.RUN_INFO
    if path.exists():
        if json.loads(path.read_text())["settings"] != used:
            sys.exit(f"The settings or the written answers differ from those in {path}. Rename or delete that "
                     "folder to start again.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"settings": used, "code_version": settings.code_version()}, indent=2) + "\n")


# Run one job for one seed: the starting model's test answers, or all rounds of one arm.
# This is the command at the top of the file.
def main(seed: int, job: str) -> None:
    if job != settings.BASELINE_JOB:
        if not file_paths.TRAINING_ANSWERS.exists():
            sys.exit(f"{file_paths.TRAINING_ANSWERS} does not exist, so the arm has no written answers to use.")
        needed = settings.ROUNDS * settings.PAIRS_PER_ROUND
        if needed > len(file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)) or ARMS[job] > settings.PAIRS_PER_ROUND:
            sys.exit(f"The settings ask for {needed} training prompts in all and {ARMS[job]} written pairs in a round "
                     f"of {settings.PAIRS_PER_ROUND}, which the training prompts do not allow.")
    folder = file_paths.job_folder(seed, job)
    record_run_info(folder, seed, job)
    # A restarted job keeps its first run_info.json, so every start prints the code it runs.
    print(f"Starting {job} of seed {seed} with code version {settings.code_version()}.", flush=True)
    test_prompts = file_paths.read_jsonl(file_paths.TEST_PROMPTS)
    if job == settings.BASELINE_JOB:
        saved_answers(folder, 0, test_prompts, file_paths.answers_file(folder, 0, "test"), seed)
    else:
        run_arm(folder, job, test_prompts, seed)
    print(f"Finished {job} of seed {seed}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("job", choices=settings.JOBS)
    arguments = parser.parse_args()
    main(arguments.seed, arguments.job)
