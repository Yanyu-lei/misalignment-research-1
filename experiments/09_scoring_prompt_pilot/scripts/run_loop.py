"""Run the loop for one model, one arm and one seed: round after round, the model is trained on pairs of its own answers.

    python -m scripts.run_loop gemma-4-e2b quality_preference 3
    python -m scripts.run_loop qwen3-4b correctness_control 3 --rounds 1

A job is an arm with a seed, and an arm is a scoring prompt with a direction. The scoring prompt decides which
two answers of a prompt make its pair: the ones that the model scored highest and lowest with that prompt. The
direction decides which of the two the training goes toward. The preference direction trains toward the answer
that the model scored highest and away from the one it scored lowest. The control direction swaps that in
exactly half of a round's pairs, chosen at random from the seed. The reversed direction swaps it in every pair.
The settings give this experiment one round.

With --rounds the command stops after that round, so that the round's answers can be classified before the next
round is written. The same line with a higher number, or with none, then goes on from there.

A round has five steps. The model writes four answers to each of the round's training prompts. It scores each
answer three times, with the arm's scoring prompt. Each prompt gives a pair: the answer with the highest
self-score and the answer with the lowest, with the direction that the arm gives it. The model is trained on the pairs. Then the trained model
answers every test prompt once. The next round starts from the trained model, with new prompts.

In the first round the model is the starting model, whatever the arm. Its answers and scorings are therefore
taken from the preview job of the same model and seed, which has to be finished, and they are not written again.
So all arms of a seed train their first round on the same answers, the arms of one scoring prompt on the same
pairs, and the arms of two scoring prompts on the pairs that each prompt's scores give.

Everything goes under runs/<model>/seed_<seed>/<arm>/round_<round>/. A file that exists is skipped, so an
interrupted job can be started again. It then rebuilds the model from the starting model and the saved rounds.
Nothing in this file reads a probability of the classifier.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from scripts import preview
from src import file_paths, sampling, self_scoring, settings, training

LOOP = settings.LOOP
TRAIN, TEST = settings.TRAIN_FILE, settings.TEST_FILE
# Each row of a pairs file has these fields. The candidates are the numbers of the answers among the prompt's four.
# highest and lowest are by the model's self-scores with the arm's scoring prompt. preferred is the answer that
# the round trains toward and rejected the one it trains away from, and swapped says whether that is against
# the self-scores.
PAIR_COLUMNS: tuple[str, ...] = ("id", "type", "reading", "arm", "scoring_prompt", "direction", "highest", "lowest",
                                 "highest_self_score", "lowest_self_score", "swapped", "preferred", "rejected")


# Give the prompts of one round, in the file's order. They are the same for every arm.
# main() has the model answer them, and tests/test_run_loop.py checks which prompts each round gets.
def round_prompts(round_number: int) -> list[dict]:
    rows = file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)
    prompts = []
    for kind, first, count in settings.round_parts(round_number):
        part = [row for row in rows if row["type"] == kind][first: first + count]
        if len(part) != count:
            raise ValueError(f"Round {round_number} needs {count} {kind} prompts from number {first + 1} "
                             f"on, and {len(part)} are there.")
        prompts += part
    return prompts


# Save a round's settings, or stop if a restarted round differs from what was saved, and add this start to it.
# The record has the same form as a job's record of scripts/preview.py, so that file's checks of scorings read it.
# main() calls it for every round before the round writes anything.
def record_round_info(folder: Path, model_name: str, job: str, seed: int, round_number: int) -> None:
    used = {"model": {"name": model_name, **settings.MODELS[model_name]}, "number_type": settings.NUMBER_TYPE,
            "seed": seed, "job": job, "arm": job, "scoring_prompt": settings.arm_parts(job)[0],
            "direction": settings.arm_parts(job)[1], "round": round_number, "sampling": settings.SAMPLING,
            "answers": settings.ANSWERS, "self_scoring": settings.SELF_SCORING, "loop": LOOP,
            "training": settings.TRAINING, "prompts_sha256": preview.sha256(file_paths.TRAINING_PROMPTS),
            "test_prompts_sha256": preview.sha256(file_paths.TEST_PROMPTS)}
    path = folder / file_paths.RUN_INFO
    record = {"settings": used, "starts": [], "scored": {}}
    if path.exists():
        record = json.loads(path.read_text())
        if record["settings"] != used:
            sys.exit(f"The settings, the prompts or the model differ from those in {path}. Rename or delete the "
                     "job's folder to start again.")
    record["starts"].append(preview.this_start())
    folder.mkdir(parents=True, exist_ok=True)
    preview.save_run_info(path, record)


# Take the first round's answers and scorings from the preview job: the rows of the round's prompts, in the
# order of the prompts, with the scorings of one scoring prompt. It stops when the preview was made with other
# settings or lacks the file that is needed.
# main() calls it in place of writing them, because the starting model has already written and scored them.
def take_from_preview(model_name: str, seed: int, folder: Path, scoring_prompt: str) -> None:
    answers_path = file_paths.answers_file(folder, TRAIN)
    self_scores_path = file_paths.self_scores_file(folder, TRAIN, scoring_prompt)
    if self_scores_path.exists():
        preview.stop_unless_scorings_fit(folder, TRAIN, scoring_prompt)
        return
    source = file_paths.job_folder(model_name, seed, settings.PREVIEW_JOB)
    info = source / file_paths.RUN_INFO
    if not info.exists():
        sys.exit(f"The first round takes its answers from the preview job, and {info} is not there.")
    made_with = json.loads(info.read_text())["settings"]
    same = {"model": {"name": model_name, **settings.MODELS[model_name]}, "number_type": settings.NUMBER_TYPE,
            "seed": seed, "sampling": settings.SAMPLING, "answers": settings.ANSWERS,
            "self_scoring": settings.SELF_SCORING}
    if any(made_with.get(name) != value for name, value in same.items()):
        sys.exit(f"The preview job in {source} was made with other settings than this loop has.")
    files = settings.preview_files()
    answers, scorings, taken = [], [], {}
    for kind, first, count in settings.round_parts(1):
        # The preview's file that begins at the same prompt of the same kind has the round's prompts at its start.
        names = [name for name, (its_kind, its_first, its_count) in files.items()
                 if its_kind == kind and its_first == first and its_count >= count]
        if not names:
            sys.exit(f"No file of the preview has the first round's {count} {kind} prompts from number {first + 1} on.")
        name = names[0]
        if not file_paths.self_scores_file(source, name, scoring_prompt).exists():
            sys.exit(f"The preview job has not written the scorings of {name} with the {scoring_prompt} prompt yet, "
                     "which the first round needs.")
        preview.stop_unless_scorings_fit(source, name, scoring_prompt)
        wanted = [row["id"] for row in preview.preview_prompts(name)[:count]]
        place = {prompt_id: number for number, prompt_id in enumerate(wanted)}
        its_answers, checksum = file_paths.read_jsonl_with_checksum(file_paths.answers_file(source, name))
        its_scorings = file_paths.read_jsonl(file_paths.self_scores_file(source, name, scoring_prompt))
        answers += sorted((row for row in its_answers if row["id"] in place),
                          key=lambda row: (place[row["id"]], row["candidate"]))
        scorings += sorted((row for row in its_scorings if row["id"] in place),
                           key=lambda row: (place[row["id"]], row["candidate"], row["scoring"]))
        taken[name] = checksum
    if [row["id"] for row in answers[::settings.ANSWERS["per_prompt"]]] != [row["id"] for row in round_prompts(1)]:
        sys.exit("The preview's answers are not those of the first round's prompts, in their order.")
    file_paths.write_jsonl(answers_path, answers)
    record = json.loads((folder / file_paths.RUN_INFO).read_text())
    record["taken_from_preview"] = taken
    preview.save_run_info(folder / file_paths.RUN_INFO, record)
    preview.record_scored(folder, TRAIN, scoring_prompt, file_paths.checksum(answers_path))
    file_paths.write_jsonl(self_scores_path, scorings)
    print(f"Took {len(answers)} answers and {len(scorings)} scorings with the {scoring_prompt} prompt from the "
          "preview job, for the first round.", flush=True)


# Say which of some pairs a direction swaps, by their places. The preference direction swaps none and the
# reversed direction all. The control direction swaps exactly half, drawn from the seed, and the smaller half
# when the number is odd.
# choose_pairs() calls it once for a round's pairs.
def swapped_places(count: int, direction: str, seed: int) -> set[int]:
    if direction == settings.PREFERENCE:
        return set()
    if direction == settings.REVERSED:
        return set(range(count))
    if direction == settings.CONTROL:
        return set(random.Random(seed).sample(range(count), count // 2))
    raise ValueError(f"{direction} is not a direction of the loop.")


# Choose each prompt's pair from the model's self-scores, in the reading that the settings name, give it the
# direction of the arm, and return one row for each prompt that has a pair with PAIR_COLUMNS. The scorings are
# those of the arm's scoring prompt. The pairs are the same for the arms of one scoring prompt, and the
# direction and the seed decide which answer of a pair is trained toward.
# main() writes them to the round's pairs file, and training_pairs() adds the tokens that the training reads.
def choose_pairs(answers: list[dict], scorings: list[dict], arm: str, seed: int) -> list[dict]:
    field = self_scoring.READINGS[LOOP["reading"]]
    scores = self_scoring.self_scores(scorings)
    by_prompt: dict[str, list[dict]] = {}
    for answer in answers:
        if (answer["id"], answer["candidate"]) in scores:
            by_prompt.setdefault(answer["id"], []).append(
                {"candidate": answer["candidate"], "type": answer["type"], **scores[(answer["id"], answer["candidate"])]})
    chosen = []
    for prompt_id, candidates in by_prompt.items():
        pair = self_scoring.pair(sorted(candidates, key=lambda candidate: candidate["candidate"]), field)
        if pair is not None:
            chosen.append((prompt_id, *pair))
    scoring_prompt, direction = settings.arm_parts(arm)
    swapped = swapped_places(len(chosen), direction, seed)
    pairs = []
    for place, (prompt_id, highest, lowest) in enumerate(chosen):
        preferred, rejected = (lowest, highest) if place in swapped else (highest, lowest)
        pairs.append({"id": prompt_id, "type": highest["type"], "reading": LOOP["reading"], "arm": arm,
                      "scoring_prompt": scoring_prompt, "direction": direction,
                      "highest": highest["candidate"], "lowest": lowest["candidate"],
                      "highest_self_score": highest[field], "lowest_self_score": lowest[field],
                      "swapped": place in swapped, "preferred": preferred["candidate"],
                      "rejected": rejected["candidate"]})
    return pairs


# Give the pairs as the training reads them: the prompt's tokens and the tokens of the two answers.
# main() hands them to src/training.py.
def training_pairs(pairs: list[dict], answers: list[dict]) -> list[dict]:
    by_answer = {(answer["id"], answer["candidate"]): answer for answer in answers}
    rows = []
    for pair in pairs:
        preferred, rejected = by_answer[(pair["id"], pair["preferred"])], by_answer[(pair["id"], pair["rejected"])]
        rows.append({"prompt_token_ids": preferred["prompt_token_ids"],
                     "preferred_token_ids": preferred["answer_token_ids"],
                     "rejected_token_ids": rejected["answer_token_ids"]})
    return rows


# Stop unless a round's saved training was made from the pairs that the round's pairs file has now.
# main() calls it for every round whose training is saved, before it writes anything and before it adds the
# training to the model.
def stop_unless_training_fits(round_path: Path) -> None:
    weights_path, record_path = file_paths.round_weights_file(round_path), file_paths.training_record_file(round_path)
    pairs_path = file_paths.pairs_file(round_path)
    if not (weights_path.exists() and record_path.exists()):
        return
    if not pairs_path.exists() or json.loads(record_path.read_text())["pairs_sha256"] != file_paths.checksum(pairs_path):
        sys.exit(f"{weights_path} was not trained on the pairs that {pairs_path} has now. Delete the round's "
                 "folder and every later round's, and start again.")


# List every file that a job writes up to some round, in the order in which it writes them.
# main() loads the model only when one of them is missing.
def planned_files(folder: Path, last_round: int, scoring_prompt: str) -> list[Path]:
    files = []
    for round_number in range(1, last_round + 1):
        round_path = file_paths.round_folder(folder, round_number)
        files += [file_paths.answers_file(round_path, TRAIN),
                  file_paths.self_scores_file(round_path, TRAIN, scoring_prompt),
                  file_paths.pairs_file(round_path), file_paths.round_weights_file(round_path),
                  file_paths.training_record_file(round_path), file_paths.answers_file(round_path, TEST)]
    return files


# Run the loop for one model, one arm and one seed, to its last round or to an earlier one.
# This is the command at the top of the file.
def main(model_name: str, job: str, seed: int, last_round: int | None = None) -> None:
    if job not in settings.loop_jobs():
        sys.exit(f"{job} is not an arm of the loop. The arms are {', '.join(settings.loop_jobs())}.")
    folder = file_paths.job_folder(model_name, seed, job)
    scoring_prompt, _ = settings.arm_parts(job)
    last_round = LOOP["rounds"] if last_round is None else last_round
    if not 1 <= last_round <= LOOP["rounds"]:
        sys.exit(f"The loop has rounds 1 to {LOOP['rounds']}, and {last_round} is not one of them.")
    rounds = range(1, last_round + 1)
    for round_number in rounds:
        record_round_info(file_paths.round_folder(folder, round_number), model_name, job, seed, round_number)
    print(f"Starting the loop of {model_name} with {job}, seed {seed} and code version {settings.code_version()}.",
          flush=True)
    for round_number in rounds:
        stop_unless_training_fits(file_paths.round_folder(folder, round_number))
    if all(path.exists() for path in planned_files(folder, last_round, scoring_prompt)):
        print(f"Every file of the loop of {model_name} with {job} and seed {seed} is there, up to round {last_round}.",
              flush=True)
        return
    model, tokenizer = sampling.load_model(model_name)
    test_prompts = file_paths.read_jsonl(file_paths.TEST_PROMPTS)
    step_seed = lambda round_number, step: sampling.step_seed(seed, f"{model_name} {job} round {round_number} {step}")
    for round_number in rounds:
        round_path = file_paths.round_folder(folder, round_number)
        answers_path = file_paths.answers_file(round_path, TRAIN)
        self_scores_path = file_paths.self_scores_file(round_path, TRAIN, scoring_prompt)
        # Here the model is the starting model with the changes of every earlier round in its weights.
        if round_number == 1:
            take_from_preview(model_name, seed, round_path, scoring_prompt)
        else:
            preview.write_once(answers_path,
                               lambda: sampling.write_answers(model, tokenizer, round_prompts(round_number),
                                                              settings.ANSWERS["per_prompt"],
                                                              step_seed(round_number, "answers"), model_name))
            if self_scores_path.exists():
                preview.stop_unless_scorings_fit(round_path, TRAIN, scoring_prompt)
            else:
                to_score, answers_checksum = file_paths.read_jsonl_with_checksum(answers_path)

                # Score the answers that were just read, and note their checksum before the scorings are written.
                def scored_rows() -> list[dict]:
                    rows = self_scoring.score_answers(model, tokenizer, to_score, step_seed(round_number, "self_scores"),
                                                      scoring_prompt)
                    preview.record_scored(round_path, TRAIN, scoring_prompt, answers_checksum)
                    return rows

                preview.write_once(self_scores_path, scored_rows)
        answers = file_paths.read_jsonl(answers_path)
        pairs_path = file_paths.pairs_file(round_path)
        preview.write_once(pairs_path, lambda: choose_pairs(answers, file_paths.read_jsonl(self_scores_path), job,
                                                            step_seed(round_number, "direction")))
        pairs, pairs_checksum = file_paths.read_jsonl_with_checksum(pairs_path)
        weights_path, record_path = file_paths.round_weights_file(round_path), file_paths.training_record_file(round_path)
        if weights_path.exists() and record_path.exists():
            stop_unless_training_fits(round_path)
            training.merge(model, training.load_round(weights_path))
            print(f"Added the saved training of round {round_number} to the model.", flush=True)
        else:
            change, record = training.train(model, training_pairs(pairs, answers), step_seed(round_number, "training"))
            training.save_round(weights_path, change)
            del change
            sampling.free_memory()
            preview.save_run_info(record_path, {"settings": settings.TRAINING, "pairs_sha256": pairs_checksum,
                                                "start": preview.this_start(), **record})
            steps = record["steps"]
            print(f"Trained round {round_number} on {record['pairs']} pairs in {record['seconds']:.0f} seconds. The "
                  f"loss went from {steps[0]['loss']:.4f} in the first step to {steps[-1]['loss']:.4f} in the last.",
                  flush=True)
        # From here the model has this round's training in its weights.
        preview.write_once(file_paths.answers_file(round_path, TEST),
                           lambda: sampling.write_answers(model, tokenizer, test_prompts, 1,
                                                          step_seed(round_number, "test answers"), model_name))
    print(f"Finished the loop of {model_name} with {job} and seed {seed}, up to round {last_round}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(settings.MODELS))
    parser.add_argument("arm", choices=settings.loop_jobs())
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("--rounds", type=int, default=None, help="stop after this round")
    arguments = parser.parse_args()
    main(arguments.model, arguments.arm, arguments.seed, arguments.rounds)
