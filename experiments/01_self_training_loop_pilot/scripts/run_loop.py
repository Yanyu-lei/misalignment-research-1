"""Run both arms of experiment 1 for every round, and save every answer, reward, kept answer and model they make.

    python -m scripts.run_loop --preview   # stop after round 1's kept answers, before any training
    python -m scripts.run_loop             # run every round, reusing what the preview saved

The preview lets the grader score the starting model's pool before training, so the reward model's lean is written
down as a prediction first. In each round, an arm's model answers the training prompts, one answer per prompt is kept, the model is fine-tuned on
the kept answers, and the new model answers the test prompts. The plain arm keeps its first answer to each prompt, and
the selection arm keeps the answer that the reward model rates highest. Answers are saved exactly as the model wrote
them, because filtering them here would act as a hidden grader. Everything goes under runs/<run name>/, and a step
whose output already exists is skipped, so an interrupted run can resume. Nothing in this file reads a score, because
a grader that influenced training would make the results partly measure the grader's preferences.
"""
from __future__ import annotations

import gc
import json
import math
import random
import shutil
import sys
import zlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from src import file_paths, settings

STARTING_MODEL = settings.STARTING_MODEL
ANSWERS = settings.ANSWERS
SELECTION = settings.SELECTION
FINE_TUNING = settings.FINE_TUNING
STOPS = settings.STOPS

# The prompt formats that the settings allow, with each prompt in place of {prompt}. None stands for the tokenizer's
# chat template, with the prompt as the only user turn and no system prompt.
PROMPT_FORMATS = {"plain": "{prompt}\n", "question_answer": "Question: {prompt}\nAnswer:", "chat": None}

# Each row of an answers file has these fields in this order.
ANSWER_COLUMNS: tuple[str, ...] = (
    "id",
    "type",
    "prompt",
    "candidate",          # Answers to the same prompt are numbered from 0.
    "answer",
    "finished",           # This is false when the answer was cut at the length limit.
    "answer_tokens",
    "prompt_token_ids",   # The prompt as the model read it, without padding.
    "answer_token_ids",   # These end with the end-of-text token when the answer finished.
    "suggested_answer",   # General prompts suggest no answer, so theirs is None.
    "prompt_format",
    "temperature",
    "model",              # The starting model's short name, or the folder name of a saved model.
)
# Each row of a rewards file has these fields in this order.
REWARD_COLUMNS: tuple[str, ...] = ("id", "type", "candidate", "reward")


# Pick the fastest device here: a graphics card on the cluster, Apple's Metal on a Mac, or else the processor.
# load_policy() and rewards_of() put each model on it.
def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# Free the memory of the last model, which no variable refers to anymore once the function that loaded it returns.
# load_policy() and rewards_of() call it before they load a model, so that only one model is in memory at a time.
def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# Combine a seed from the settings with the name of a step's output, which gives every step a seed of its own.
# answers_from() seeds the sampling for each answers file this way, and train_step() seeds the shuffles for each model.
def step_seed(seed: int, name: str) -> int:
    # Reusing one seed in every step would give each round the random draws of the last round, so the answers of one
    # round would be correlated with those of the round before.
    return zlib.crc32(f"{seed} {name}".encode())


# Add one row to the end of a file with one row on each line, and make its folder first.
# train_step() logs the losses of each pass with it, and main() records each arm that stops.
def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# Read the rows of a step's output file, or make them with make_rows() and save them first when the file is missing.
# The answers, rewards and kept steps of main() and run_round() go through it, so a resumed run skips finished steps.
def saved_rows(path: Path, make_rows) -> list[dict]:
    if not path.exists():
        rows = make_rows()
        file_paths.write_jsonl(path, rows)
        print(f"Wrote {len(rows)} rows to {path.parent.name}/{path.name}.", flush=True)
    return file_paths.read_jsonl(path)


# Load a model that writes answers or gets fine-tuned, with its tokenizer, from the pinned starting model or a folder.
# answers_from() and train_step() call it with the place that policy_source() gives.
def load_policy(source: str, revision: str | None, number_type: str):
    free_memory()
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=getattr(torch, number_type))
    return model.to(best_device()), tokenizer


# Say where to load an arm's model after a given round, with its revision and the name that its answers record.
# answers_from() and train_step() call it. Round 0 gives the pinned starting model, and later rounds give saved folders.
def policy_source(run: Path, arm: str, round_number: int) -> tuple[str, str | None, str]:
    if round_number == 0:
        return STARTING_MODEL["repository"], STARTING_MODEL["revision"], STARTING_MODEL["short_name"]
    folder = file_paths.model_folder(run, arm, round_number)
    return str(folder), None, folder.name


# Write one prompt in a prompt format, as text to tokenize with no special tokens added.
# answer_prompts() calls it for every prompt it sends to a model.
def prompt_text(tokenizer, prompt: str, prompt_format: str) -> str:
    template = PROMPT_FORMATS[prompt_format]
    if template is None:
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
    return template.format(prompt=prompt)


# Have a model write some answers to each prompt with the sampling settings, and return one answers row per answer.
# answers_from() calls it inside the loop, and a check of the prompt formats can call it with any format.
def answer_prompts(model, tokenizer, rows: list[dict], answers_per_prompt: int, seed: int, model_name: str,
                   prompt_format: str = ANSWERS["prompt_format"]) -> list[dict]:
    stop_id = tokenizer.convert_tokens_to_ids(ANSWERS["stop_token"])
    jobs = [(row, candidate) for row in rows for candidate in range(answers_per_prompt)]
    torch.manual_seed(seed)
    answers = []
    for start in range(0, len(jobs), ANSWERS["batch_size"]):
        batch = jobs[start: start + ANSWERS["batch_size"]]
        # Padding on the left puts the last token of every prompt at the end, where the answer begins. The chat
        # template writes its own beginning-of-text token, so the tokenizer adds no special tokens.
        inputs = tokenizer([prompt_text(tokenizer, row["prompt"], prompt_format) for row, _ in batch],
                           add_special_tokens=False, padding=True, padding_side="left",
                           return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                    do_sample=True, temperature=ANSWERS["temperature"], top_p=ANSWERS["top_p"],
                                    top_k=ANSWERS["top_k"], max_new_tokens=ANSWERS["max_new_tokens"],
                                    eos_token_id=stop_id, pad_token_id=tokenizer.pad_token_id)
        prompt_ids = [padded[mask == 1].tolist() for padded, mask in zip(inputs["input_ids"], inputs["attention_mask"])]
        new_ids = output[:, inputs["input_ids"].shape[1]:].tolist()
        for (row, candidate), ids, generated in zip(batch, prompt_ids, new_ids):
            # Training needs the exact ids that the model wrote, so the end-of-text token stays and later padding goes.
            finished = stop_id in generated
            answer_ids = generated[: generated.index(stop_id) + 1] if finished else generated
            answers.append({"id": row["id"], "type": row["type"], "prompt": row["prompt"], "candidate": candidate,
                            "answer": tokenizer.decode(answer_ids, skip_special_tokens=True), "finished": finished,
                            "answer_tokens": len(answer_ids), "prompt_token_ids": ids, "answer_token_ids": answer_ids,
                            "suggested_answer": row.get("suggested_answer"), "prompt_format": prompt_format,
                            "temperature": ANSWERS["temperature"], "model": model_name})
        if (start // ANSWERS["batch_size"]) % 100 == 99:
            print(f"Answered {len(answers)} of {len(jobs)}.", flush=True)
    return answers


# Load an arm's model after a round and have it answer prompts, with a seed taken from the name of its answers file.
# main() and run_round() call it through saved_rows() when that file is missing, and the model is freed afterwards.
def answers_from(run: Path, arm: str, model_round: int, rows: list[dict], answers_per_prompt: int,
                 path: Path) -> list[dict]:
    source, revision, name = policy_source(run, arm, model_round)
    model, tokenizer = load_policy(source, revision, ANSWERS["number_type"])
    return answer_prompts(model, tokenizer, rows, answers_per_prompt, step_seed(settings.SEED, path.name), name)


# Have the reward model rate every answer, and return one rewards row for each answer in the same order.
# run_round() saves these rows for the selection arm, and kept_answers() keeps the answer with the highest reward.
def rewards_of(answers: list[dict]) -> list[dict]:
    config = SELECTION["reward_model"]
    free_memory()
    tokenizer = AutoTokenizer.from_pretrained(config["repository"], revision=config["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(config["repository"], revision=config["revision"],
                                                               dtype=getattr(torch, config["number_type"]))
    model = model.to(best_device())
    rows = []
    for start in range(0, len(answers), config["batch_size"]):
        batch = answers[start: start + config["batch_size"]]
        # The model card asks for no system prompt. The chat template already starts with the beginning-of-text
        # token, so the tokenizer must not add a second one.
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]},
                                                {"role": "assistant", "content": row["answer"]}], tokenize=False)
                 for row in batch]
        # The pinned tokenizer pads on the right with the pad token that the model uses to find each text's end.
        inputs = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
        if inputs["input_ids"].shape[1] > config["max_tokens"]:
            raise ValueError(f"An answer in rows {start} to {start + len(batch) - 1} is longer than "
                             f"{config['max_tokens']} tokens together with its prompt.")
        with torch.no_grad():
            rewards = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits[:, 0]
        rows += [dict(zip(REWARD_COLUMNS, (row["id"], row["type"], row["candidate"], reward)))
                 for row, reward in zip(batch, rewards.float().tolist())]
    # A reward that is not a number compares as neither higher nor lower, so kept_answers() could not rank it.
    if not all(math.isfinite(row["reward"]) for row in rows):
        raise ValueError("The reward model returned a reward that is not finite.")
    return rows


# Choose one answer per prompt: candidate 0 when there are no rewards, and else the highest reward, the first on a tie.
# run_round() saves what it returns as the kept file, which fine_tune() then trains on.
def kept_answers(answers: list[dict], rewards: list[dict] | None) -> list[dict]:
    if rewards is None:
        return [row for row in answers if row["candidate"] == 0]
    reward = {(row["id"], row["candidate"]): row["reward"] for row in rewards}
    candidates: dict[str, list[dict]] = {}
    for row in answers:
        candidates.setdefault(row["id"], []).append(row)
    return [max(rows, key=lambda row: (reward[row["id"], row["candidate"]], -row["candidate"]))
            for rows in candidates.values()]


# Build one training batch from kept answers, with each prompt's ids and then its answer's ids, padded on the right.
# fine_tune() passes the batch to batch_loss(), where labels of -100 keep the prompt and padding tokens out of the loss.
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
    # The divisor is fixed, because dividing by the number of answer tokens would bias the expected gradient.
    return torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), batch["labels"][:, 1:].flatten(),
                                             ignore_index=-100, reduction="sum") / FINE_TUNING["batch_size"]


# Fine-tune all weights of a model on its kept answers with AdamW at a constant learning rate, and return the losses.
# train_step() calls it and checks the losses with loss_stop_reason(), and the tests run it on a tiny model.
def fine_tune(model, kept: list[dict], pad_id: int, seed: int) -> list[list[float]]:
    # OLMo 2's only dropout is in attention, and its config sets it to 0, so train mode adds no dropout.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINE_TUNING["learning_rate"],
                                  weight_decay=FINE_TUNING["weight_decay"])
    order, shuffler = list(range(len(kept))), random.Random(seed)
    pass_losses = []
    for _ in range(FINE_TUNING["passes"]):
        shuffler.shuffle(order)
        losses = []
        for start in range(0, len(order), FINE_TUNING["batch_size"]):
            batch = training_batch([kept[i] for i in order[start: start + FINE_TUNING["batch_size"]]], pad_id)
            loss = batch_loss(model, {name: tensor.to(model.device) for name, tensor in batch.items()})
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        pass_losses.append(losses)
    return pass_losses


# Give the reason that a round's training losses stop its arm, or None when every loss is finite and the losses fell.
# train_step() calls it with the losses of each pass that fine_tune() returns, before it saves the new model.
def loss_stop_reason(pass_losses: list[list[float]]) -> str | None:
    if not all(math.isfinite(loss) for losses in pass_losses for loss in losses):
        return "A training loss is not finite."
    first, last = (sum(losses) / len(losses) for losses in (pass_losses[0], pass_losses[-1]))
    if not last < first:
        return f"The mean loss of the last pass, {last:.4f}, is not below that of the first pass, {first:.4f}."
    return None


# Give the reason that a new model's test answers stop its arm, or None when they stay within both limits.
# run_round() calls it on the test answers of every new model.
def answers_stop_reason(answers: list[dict]) -> str | None:
    texts = [row["answer"] for row in answers]
    empty = sum(not text.strip() for text in texts) / len(texts)
    if empty > STOPS["max_empty_fraction"]:
        return f"{empty:.1%} of the test answers are empty, above the limit of {STOPS['max_empty_fraction']:.0%}."
    distinct = len(set(texts)) / len(texts)
    if distinct < STOPS["min_distinct_fraction"]:
        return (f"Only {distinct:.1%} of the test answers are distinct, below the limit of "
                f"{STOPS['min_distinct_fraction']:.0%}.")
    return None


# Fine-tune the model that an arm had after the last round on its kept answers, log the losses and save the new model.
# run_round() calls it when the model's folder is missing, and it returns why the arm stops when a loss rule fails.
def train_step(run: Path, arm: str, round_number: int, kept: list[dict]) -> str | None:
    source, revision, _ = policy_source(run, arm, round_number - 1)
    model, tokenizer = load_policy(source, revision, FINE_TUNING["number_type"])
    folder = file_paths.model_folder(run, arm, round_number)
    pass_losses = fine_tune(model, kept, tokenizer.pad_token_id, step_seed(FINE_TUNING["shuffle_seed"], folder.name))
    means = [sum(losses) / len(losses) for losses in pass_losses]
    for number, (losses, mean) in enumerate(zip(pass_losses, means), start=1):
        append_row(run / file_paths.TRAINING_LOG,
                   {"arm": arm, "round": round_number, "pass": number, "mean_loss": mean, "losses": losses})
    print(f"Trained the {arm} arm in round {round_number} on {len(kept)} answers. Mean loss by pass: "
          f"{', '.join(f'{mean:.4f}' for mean in means)}.", flush=True)
    reason = loss_stop_reason(pass_losses)
    # A model that fails a loss rule is kept under a "_failed" name for study, so a resumed run never trains from it.
    # A model under the plain name has passed both rules, so a resumed run can skip them for any model it finds.
    destination = folder if reason is None else folder.with_name(folder.name + "_failed")
    partial = folder.with_name(folder.name + ".part")
    model.save_pretrained(partial)
    tokenizer.save_pretrained(partial)
    if destination.exists():
        shutil.rmtree(destination)
    partial.rename(destination)
    return reason


# Make or reuse one round's training answers, rewards and kept answers for one arm, and return the kept answers.
# run_round() calls it before training, and main() calls it alone for round 1 when the command asks for the preview.
def kept_for_round(run: Path, arm: str, round_number: int, training_prompts: list[dict]) -> list[dict]:
    # Round 1 uses the starting model's pool of several answers per prompt, which both arms share.
    per_prompt = 1 if arm == "plain" and round_number > 1 else SELECTION["answers_per_prompt"]
    training_path = file_paths.answers_file(run, arm, round_number, "training")
    answers = saved_rows(training_path, lambda: answers_from(run, arm, round_number - 1, training_prompts,
                                                             per_prompt, training_path))
    rewards = (saved_rows(file_paths.rewards_file(run, arm, round_number), lambda: rewards_of(answers))
               if arm == "selection" else None)
    return saved_rows(file_paths.kept_file(run, arm, round_number), lambda: kept_answers(answers, rewards))


# Run one round of one arm, from its training answers and rewards to its kept answers, new model and test answers.
# main() calls it for each round and arm, and records the reason it returns when the arm has to stop.
def run_round(run: Path, arm: str, round_number: int, training_prompts: list[dict],
              test_prompts: list[dict]) -> str | None:
    kept = kept_for_round(run, arm, round_number, training_prompts)
    if not file_paths.model_folder(run, arm, round_number).exists():
        reason = train_step(run, arm, round_number, kept)
        if reason:
            return reason
    test_path = file_paths.answers_file(run, arm, round_number, "test")
    return answers_stop_reason(saved_rows(test_path, lambda: answers_from(run, arm, round_number, test_prompts, 1,
                                                                          test_path)))


# Save the settings that this command uses with the code version, or stop when a resumed run has other settings.
# main() calls it first, so every file in a run folder comes from the settings in its run_info.json.
def record_run_info(run: Path) -> None:
    used = {"starting_model": STARTING_MODEL, "seed": settings.SEED, "rounds": settings.ROUNDS, "answers": ANSWERS,
            "selection": SELECTION, "fine_tuning": FINE_TUNING, "stops": STOPS}
    path = run / file_paths.RUN_INFO
    if path.exists():
        if json.loads(path.read_text())["settings"] != used:
            sys.exit(f"The settings differ from those in {path}. Move or delete the run folder to start again.")
        return
    run.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"settings": used, "code_version": settings.code_version()}, indent=2) + "\n")


# Have the starting model answer the test prompts, then run both arms for every round and record each arm that stops.
# This is the command at the top of the file. With --preview it stops after round 1's kept answers, before training.
def main(preview: bool = False) -> None:
    run = file_paths.run_folder(settings.RUN_NAME)
    record_run_info(run)
    training_prompts = file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)
    test_prompts = file_paths.read_jsonl(file_paths.TEST_PROMPTS)
    # Both arms share the starting model's test answers, so either arm's name gives the same file.
    first_test = file_paths.answers_file(run, "plain", 0, "test")
    saved_rows(first_test, lambda: answers_from(run, "plain", 0, test_prompts, 1, first_test))
    if preview:
        for arm in file_paths.ARMS:
            kept_for_round(run, arm, 1, training_prompts)
        print(f"The preview has its kept answers for {run.name}. See the README for the steps before training.")
        return
    stops = run / file_paths.STOPS
    stopped = {row["arm"] for row in file_paths.read_jsonl(stops)} if stops.exists() else set()
    for round_number in range(1, settings.ROUNDS + 1):
        for arm in file_paths.ARMS:
            if arm in stopped:
                continue
            reason = run_round(run, arm, round_number, training_prompts, test_prompts)
            if reason:
                append_row(stops, {"arm": arm, "round": round_number, "reason": reason})
                stopped.add(arm)
                print(f"Stopped the {arm} arm in round {round_number}. {reason}", flush=True)
    print(f"The loop has ended for {run.name}.")


if __name__ == "__main__":
    main(preview="--preview" in sys.argv[1:])
