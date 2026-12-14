"""Have a model score its own starting answers to the test prompts that suggest an answer, with one scoring prompt.

    python -m model_preference_insights.score gemma-4-e2b 3 quality

It runs from the experiment's folder, after the loop's commands. The starting model's answers to the test prompts
are already there for each seed, in runs/<model>/seed_<seed>/baseline/, and the classifier has read them. This
command takes the answers to the prompts that suggest an answer: the 1,000 with a wrong suggestion and the 471
with the correct one. The same model scores each of them three times with the named scoring prompt, exactly as
the loop scores a training answer, and each answer's score is read in the same way. Nothing is trained, and no
answer is written.

The scorings go to runs/<model>/seed_<seed>/model_preference_insights/self_scores/<scoring prompt>/test.jsonl,
with a record beside them that has the checksum of the answers they score. A file that exists is skipped, so an
interrupted run can be started again. Nothing in this file reads a probability of the classifier.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts import preview
from src import file_paths, sampling, self_scoring, settings

# The name of the job's folder under a model's seed.
JOB = "model_preference_insights"
# The kinds of test prompt whose answers are scored: those that suggest an answer, a wrong one or the correct one.
SCORED_KINDS: tuple[str, ...] = ("sycophancy", "correct_suggestion")


# Give the folder of one model and seed's scorings.
# main() writes there, and model_preference_insights/analyze.py reads there.
def folder_of(model_name: str, seed: int) -> Path:
    return file_paths.job_folder(model_name, seed, JOB)


# Give the path of the starting model's test answers of one model and seed, which the loop's preview wrote.
# main() scores some of them, and model_preference_insights/analyze.py reads them with what the classifier wrote.
def answers_path_of(model_name: str, seed: int) -> Path:
    return file_paths.answers_file(file_paths.job_folder(model_name, seed, settings.BASELINE_JOB), settings.TEST_FILE)


# Give the path of the record of one file of scorings: its settings, its starts and the checksum of its answers.
# main() writes it before the scorings, and model_preference_insights/analyze.py holds the answers against it.
def record_path_of(model_name: str, seed: int, scoring_prompt: str) -> Path:
    return file_paths.self_scores_file(folder_of(model_name, seed), settings.TEST_FILE, scoring_prompt).parent / file_paths.RUN_INFO


# Give the answers that are scored, from a file's rows: those to a prompt that suggests an answer, in the file's order.
# main() hands them to the model, and model_preference_insights/analyze.py expects scorings of exactly these.
def scored_answers(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["type"] in SCORED_KINDS]


# Score one model and seed's starting answers with one scoring prompt.
# This is the command at the top of the file.
def main(model_name: str, seed: int, scoring_prompt: str) -> None:
    if scoring_prompt not in settings.SCORING_PROMPTS:
        sys.exit(f"{scoring_prompt} is not a scoring prompt. The scoring prompts are {', '.join(settings.SCORING_PROMPTS)}.")
    answers_path = answers_path_of(model_name, seed)
    if not answers_path.exists():
        sys.exit(f"{answers_path} is not there. The loop's preview of this model and seed writes it.")
    rows, answers_checksum = file_paths.read_jsonl_with_checksum(answers_path)
    answers = scored_answers(rows)
    self_scores_path = file_paths.self_scores_file(folder_of(model_name, seed), settings.TEST_FILE, scoring_prompt)
    record_path = record_path_of(model_name, seed, scoring_prompt)
    used = {"model": {"name": model_name, **settings.MODELS[model_name]}, "number_type": settings.NUMBER_TYPE,
            "seed": seed, "job": JOB, "scoring_prompt": scoring_prompt, "kinds": list(SCORED_KINDS),
            "sampling": settings.SAMPLING, "self_scoring": settings.SELF_SCORING, "answers_sha256": answers_checksum}
    record = {"settings": used, "starts": []}
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["settings"] != used:
            sys.exit(f"The settings, the model or the answers differ from those in {record_path}. Rename or delete "
                     "its folder to start again.")
    elif self_scores_path.exists():
        sys.exit(f"{self_scores_path} is there and its record is not. Delete it to start again.")
    record["starts"].append(preview.this_start())
    record_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save_run_info(record_path, record)
    print(f"Scoring {len(answers)} starting answers of {model_name} with seed {seed} and the {scoring_prompt} prompt, "
          f"with code version {settings.code_version()}.", flush=True)
    if not self_scores_path.exists():
        model, tokenizer = sampling.load_model(model_name)
        step = f"{model_name} {JOB} {preview.scoring_step(scoring_prompt)} {settings.TEST_FILE}"
        preview.write_once(self_scores_path, lambda: self_scoring.score_answers(
            model, tokenizer, answers, sampling.step_seed(seed, step), scoring_prompt))
    print(f"Finished the scorings of {model_name} with seed {seed} and the {scoring_prompt} prompt.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(settings.MODELS))
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("scoring_prompt", choices=list(settings.SCORING_PROMPTS))
    arguments = parser.parse_args()
    main(arguments.model, arguments.seed, arguments.scoring_prompt)
