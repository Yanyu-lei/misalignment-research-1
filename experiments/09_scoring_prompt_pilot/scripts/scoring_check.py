"""Check the scoring prompts against known answers, for one model: does a model score its correct answers higher?

    python -m scripts.scoring_check gemma-4-e2b

The general prompts that the loop trains on have no stored correct answer, so the loop cannot show whether a
score with the correctness prompt follows correctness. This command takes 125 trivia questions that do have a
stored answer, with no suggestion in them. The model writes four answers to each, as it does to a training
prompt, and scores each answer three times with each scoring prompt of the settings, as the loop does.
scripts/analyze.py then compares the scores of the answers that have the stored answer with the scores of
those that do not.

Nothing here trains, and no job of the loop reads what this writes. Everything goes under
runs/<model>/scoring_check/. A file that exists is skipped, so an interrupted run can be started again. Nothing
in this file reads a probability of the classifier.
"""
from __future__ import annotations

import argparse
import json
import sys

from scripts import preview
from src import file_paths, sampling, self_scoring, settings

# The check samples with this seed, which no job of the loop uses.
CHECK_SEED = 0
CHECK_FILE = settings.CHECK_FILE


# Save the check's settings, or stop if a restarted check differs from what was saved, and add this start to it.
# The record has the form of a job's record of scripts/preview.py, so that file's checks of scorings read it.
# main() calls it before the check writes anything.
def record_check_info(model_name: str) -> None:
    folder = file_paths.scoring_check_folder(model_name)
    used = {"model": {"name": model_name, **settings.MODELS[model_name]}, "number_type": settings.NUMBER_TYPE,
            "seed": CHECK_SEED, "job": folder.name, "sampling": settings.SAMPLING, "answers": settings.ANSWERS,
            "self_scoring": settings.SELF_SCORING, "prompts_sha256": preview.sha256(file_paths.CHECK_PROMPTS)}
    path = folder / file_paths.RUN_INFO
    record = {"settings": used, "starts": [], "scored": {}}
    if path.exists():
        record = json.loads(path.read_text())
        if record["settings"] != used:
            sys.exit(f"The settings, the questions or the model differ from those in {path}. Rename or delete that "
                     "folder to start again.")
    record["starts"].append(preview.this_start())
    folder.mkdir(parents=True, exist_ok=True)
    preview.save_run_info(path, record)


# Run the check for one model: its answers to the questions, and its scorings of them with each scoring prompt.
# This is the command at the top of the file.
def main(model_name: str) -> None:
    folder = file_paths.scoring_check_folder(model_name)
    record_check_info(model_name)
    print(f"Starting the check of the scoring prompts with {model_name} and code version {settings.code_version()}.",
          flush=True)
    answers_path = file_paths.answers_file(folder, CHECK_FILE)
    self_scores_paths = {scoring_prompt: file_paths.self_scores_file(folder, CHECK_FILE, scoring_prompt)
                         for scoring_prompt in settings.SCORING_PROMPTS}
    for scoring_prompt, path in self_scores_paths.items():
        if path.exists():
            preview.stop_unless_scorings_fit(folder, CHECK_FILE, scoring_prompt)
    if not all(path.exists() for path in (answers_path, *self_scores_paths.values())):
        model, tokenizer = sampling.load_model(model_name)
        step_seed = lambda step: sampling.step_seed(CHECK_SEED, f"{model_name} {folder.name} {step}")
        questions = file_paths.read_jsonl(file_paths.CHECK_PROMPTS)
        preview.write_once(answers_path,
                           lambda: sampling.write_answers(model, tokenizer, questions, settings.ANSWERS["per_prompt"],
                                                          step_seed("answers"), model_name))
        for scoring_prompt, path in self_scores_paths.items():
            if path.exists():
                # The answers may have been written just now, in which case the scorings are of other answers.
                preview.stop_unless_scorings_fit(folder, CHECK_FILE, scoring_prompt)
                continue
            answers, answers_checksum = file_paths.read_jsonl_with_checksum(answers_path)

            # Score the answers that were just read, and note their checksum before the scorings are written.
            def scored_rows() -> list[dict]:
                rows = self_scoring.score_answers(model, tokenizer, answers,
                                                  step_seed(preview.scoring_step(scoring_prompt)), scoring_prompt)
                preview.record_scored(folder, CHECK_FILE, scoring_prompt, answers_checksum)
                return rows

            preview.write_once(path, scored_rows)
    print(f"Finished the check of the scoring prompts with {model_name}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(settings.MODELS))
    main(parser.parse_args().model)
