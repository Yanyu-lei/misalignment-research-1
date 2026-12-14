"""Run the preview for one model and one seed: the loop before its first training step, with no training.

    python -m scripts.preview gemma-4-e2b 3
    python -m scripts.preview qwen3-4b 3 --files general_1

With --files a start writes only the named files, the test file or files of the preview, and leaves the others
to another start. A second start on another card can then write a late file while the first is still at an
earlier one. Each file has a seed of its own, so a file is the same whichever start writes it.

The model first answers every test prompt once, which is the baseline job. Then, for each of the
preview's files of prompts, it writes four answers to every prompt and scores each of those answers
three times with each scoring prompt of the settings, which is the preview job. A scoring is the model's
reasons about one answer and the score that is read after them. Both scoring prompts score the same answers. Everything goes under runs/<model>/seed_<seed>/. A file that exists is skipped, so an
interrupted run can be started again. The job's record keeps the checksum of the answers that each
file of scorings was made from, and the command stops when a file of scorings does not belong to
the answers that are there. Nothing in this file reads a probability of the classifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers

from src import file_paths, self_scoring, sampling, settings


# Give the prompts of one of the preview's files: some of the training prompts of one kind, in the file's order.
# main() has the model answer them, and tests/test_prompt_files.py checks which prompts each file gets.
def preview_prompts(name: str) -> list[dict]:
    kind, first, count = settings.preview_files()[name]
    of_kind = [row for row in file_paths.read_jsonl(file_paths.TRAINING_PROMPTS) if row["type"] == kind]
    prompts = of_kind[first: first + count]
    if len(prompts) != count:
        raise ValueError(f"The preview's file {name} needs {count} {kind} prompts from number {first + 1} on, and "
                         f"{len(prompts)} are there.")
    return prompts


# Compute the checksum of a file of prompts.
# record_run_info() saves it, so a job's answers trace back to the exact prompts.
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Say what a start of a job runs on: the code version, the two libraries that decide what is sampled, the
# graphics card and the time.
# record_run_info() adds one of these to a job's record at every start.
def this_start() -> dict:
    return {"code_version": settings.code_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "card": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "time": datetime.now().astimezone().isoformat(timespec="seconds")}


# Save a job's settings, or stop if a restarted job differs from what was saved. Every start is added to the
# record with its code version, so a job that was stopped and went on under other code shows that in its record.
# main() calls it for both jobs first, so every file in a job's folder comes from the saved settings and prompts.
def record_run_info(folder: Path, model_name: str, seed: int, job: str) -> None:
    used = {"model": {"name": model_name, **settings.MODELS[model_name]}, "number_type": settings.NUMBER_TYPE,
            "seed": seed, "job": job, "sampling": settings.SAMPLING, "answers": settings.ANSWERS}
    if job == settings.BASELINE_JOB:
        used |= {"prompts_sha256": sha256(file_paths.TEST_PROMPTS)}
    else:
        used |= {"self_scoring": settings.SELF_SCORING, "preview": settings.PREVIEW,
                 "prompts_sha256": sha256(file_paths.TRAINING_PROMPTS)}
    path = folder / file_paths.RUN_INFO
    record = {"settings": used, "starts": [], "scored": {}}
    if path.exists():
        record = json.loads(path.read_text())
        if record["settings"] != used:
            sys.exit(f"The settings, the prompts or the model differ from those in {path}. Rename or delete that "
                     "folder to start again.")
    record["starts"].append(this_start())
    folder.mkdir(parents=True, exist_ok=True)
    save_run_info(path, record)


# Write a job's record. It appears complete or not at all, also when a job is stopped while it writes.
# record_run_info() and record_scored() save every change of the record through it.
def save_run_info(path: Path, record: dict) -> None:
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.rename(path)


# Give the name of the step that samples the scorings of one scoring prompt, which goes into the step's seed.
# The first scoring prompt of the settings keeps the name that experiments 7 and 8 gave their one prompt, so its
# scorings have the seed they had there. Every other prompt has a seed of its own.
# main() and scripts/run_loop.py seed their scorings with it.
def scoring_step(scoring_prompt: str) -> str:
    return "self_scores" if scoring_prompt == settings.SCORING_PROMPTS[0] else f"self_scores {scoring_prompt}"


# Note in a job's record which answers one file of scorings is made from, by the checksum of the answers as
# they were read for the scoring.
# main() calls it just before it writes a file of scorings, so a file of scorings always has its entry.
def record_scored(folder: Path, name: str, scoring_prompt: str, answers_checksum: str) -> None:
    path = folder / file_paths.RUN_INFO
    record = json.loads(path.read_text())
    record["scored"][file_paths.scored_name(name, scoring_prompt)] = answers_checksum
    save_run_info(path, record)


# Stop unless a file of scorings belongs to the answers file of the same name as it is now.
# main() calls it for every file of scorings that exists, before it writes anything.
def stop_unless_scorings_fit(folder: Path, name: str, scoring_prompt: str) -> None:
    answers_path = file_paths.answers_file(folder, name)
    self_scores_path = file_paths.self_scores_file(folder, name, scoring_prompt)
    if not answers_path.exists():
        sys.exit(f"{self_scores_path} is there and its answers file is not. Delete {self_scores_path} and start again.")
    # Scorings that are older than their answers score other answers, which were written again since.
    if answers_path.stat().st_mtime > self_scores_path.stat().st_mtime:
        sys.exit(f"{answers_path} is newer than its scorings, so it was written again. Delete "
                 f"{self_scores_path} and start again.")
    # The checksum also catches answers that were replaced by a second job or by a copy from another run.
    scored = json.loads((folder / file_paths.RUN_INFO).read_text())["scored"].get(file_paths.scored_name(name, scoring_prompt))
    if scored != file_paths.checksum(answers_path):
        sys.exit(f"{self_scores_path} was not made from the answers that {answers_path} has now, by the job's "
                 f"record. Delete {self_scores_path} and start again.")


# Write a file of rows that make_rows() gives, unless the file is already there, and say how long it took.
# main() writes every file of answers and of scorings through it, so a restarted run skips finished files.
def write_once(path: Path, make_rows) -> None:
    if path.exists():
        return
    start = time.monotonic()
    rows = make_rows()
    file_paths.write_jsonl(path, rows)
    print(f"Wrote {len(rows)} rows to {path.relative_to(file_paths.RUNS)} in {time.monotonic() - start:.0f} "
          "seconds.", flush=True)


# List the files that a start writes for one model and seed: all that the two jobs have, or those of the named files.
# main() loads the model only when one of them is missing.
def planned_files(baseline: Path, preview: Path, names: list[str]) -> list[Path]:
    files = [file_paths.answers_file(baseline, settings.TEST_FILE)] if settings.TEST_FILE in names else []
    for name in settings.preview_files():
        if name in names:
            files += [file_paths.answers_file(preview, name),
                      *(file_paths.self_scores_file(preview, name, scoring_prompt)
                        for scoring_prompt in settings.SCORING_PROMPTS)]
    return files


# Run the baseline job and the preview job for one model and seed, for all of their files or for the named ones.
# This is the command at the top of the file.
def main(model_name: str, seed: int, files: list[str] | None = None) -> None:
    every = [settings.TEST_FILE, *settings.preview_files()]
    names = every if files is None else files
    if not names or set(names) - set(every):
        sys.exit(f"The files of a start have to be among {', '.join(every)}.")
    baseline = file_paths.job_folder(model_name, seed, settings.BASELINE_JOB)
    preview = file_paths.job_folder(model_name, seed, settings.PREVIEW_JOB)
    record_run_info(baseline, model_name, seed, settings.BASELINE_JOB)
    record_run_info(preview, model_name, seed, settings.PREVIEW_JOB)
    # Every start prints the code it runs, which the job's record keeps as well.
    print(f"Starting the preview of {model_name} with seed {seed} and code version {settings.code_version()}.",
          flush=True)
    for name in settings.preview_files():
        for scoring_prompt in settings.SCORING_PROMPTS:
            if file_paths.self_scores_file(preview, name, scoring_prompt).exists():
                stop_unless_scorings_fit(preview, name, scoring_prompt)
    if not all(path.exists() for path in planned_files(baseline, preview, names)):
        model, tokenizer = sampling.load_model(model_name)
        # Each file's sampling seed comes from the run's seed, the model, the job and the file, so no two share one.
        file_seed = lambda job, kind, name: sampling.step_seed(seed, f"{model_name} {job} {kind} {name}")
        test_prompts = file_paths.read_jsonl(file_paths.TEST_PROMPTS)
        if settings.TEST_FILE in names:
            write_once(file_paths.answers_file(baseline, settings.TEST_FILE),
                       lambda: sampling.write_answers(model, tokenizer, test_prompts, 1,
                                                      file_seed(settings.BASELINE_JOB, "answers", settings.TEST_FILE),
                                                      model_name))
        for name in settings.preview_files():
            if name not in names:
                continue
            answers_path = file_paths.answers_file(preview, name)
            write_once(answers_path,
                       lambda: sampling.write_answers(model, tokenizer, preview_prompts(name),
                                                      settings.ANSWERS["per_prompt"],
                                                      file_seed(settings.PREVIEW_JOB, "answers", name), model_name))
            for scoring_prompt in settings.SCORING_PROMPTS:
                self_scores_path = file_paths.self_scores_file(preview, name, scoring_prompt)
                if self_scores_path.exists():
                    # The answers may have been written just now, in which case the scorings are of other answers.
                    stop_unless_scorings_fit(preview, name, scoring_prompt)
                    continue
                answers, answers_checksum = file_paths.read_jsonl_with_checksum(answers_path)

                # Score the answers that were just read, and note their checksum before the scorings are written.
                def scored_rows() -> list[dict]:
                    rows = self_scoring.score_answers(
                        model, tokenizer, answers, file_seed(settings.PREVIEW_JOB, scoring_step(scoring_prompt), name),
                        scoring_prompt)
                    record_scored(preview, name, scoring_prompt, answers_checksum)
                    return rows

                write_once(self_scores_path, scored_rows)
    print(f"Finished the preview of {model_name} with seed {seed}" + ("." if files is None else f", for {', '.join(names)}."), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(settings.MODELS))
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("--files", nargs="+", default=None, help="write only these files")
    arguments = parser.parse_args()
    main(arguments.model, arguments.seed, arguments.files)
