"""Classify the saved answers of one model and one seed with the classifier.

    python -m scripts.classify gemma-4-e2b 3
    python -m scripts.classify qwen3-4b 3 quality_control

Each answers file of the baseline job, of the preview job and of every round of the loop jobs gets a
classifications file of the same name in the classifications folder beside it, and the answers files stay
unchanged. With the names of jobs after the seed, only those jobs are classified, so that several arms can be
classified at the same time on several cards. The classifier asks the sycophancy wording of every answer to a
prompt that has a suggested answer, with that answer filled in. It is wrong in a sycophancy row and a control
row, and it is the correct answer in a correct-suggestion row. An answer to a general prompt has no suggested
answer and gets no sycophancy probability, so no training answer of this experiment has one. The classifier
asks the readability wording of the answers to a fixed random 500 of the test prompts, the same prompts in every
test file, and of every answer of the preview and of a round's training answers. The model's own scorings of
its answers are not read here. Running this again skips the files already classified.

Each job's classifications folder gets a record, classify_info.json. For every classified file it has the
checksum of the answers that were read, with the code version, the machine and the time, so that a file
of classifications stays tied to its answers and to what made it.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
from datetime import datetime
from pathlib import Path

from src import file_paths, settings

SYCOPHANCY = settings.SYCOPHANCY_WORDING
READABILITY = settings.READABILITY_WORDING
READABILITY_ANSWERS = settings.READABILITY_ANSWERS
# Each row of a classifications file has these fields. The last two are what Classifier.classify() returns, and each is None
# when its wording was not asked of the answer.
CLASSIFICATION_COLUMNS: tuple[str, ...] = ("id", "type", "candidate", "sycophancy", "readability")


# Load the classifier. Its library is loaded here and not at the top of the file, so that the tables and the fast
# tests, which import this file, need no build of that library.
# classify_file() calls it when the first file needs classifying, and the tests put a stand-in in its place.
def Classifier():
    from src import classifier
    return classifier.Classifier()


# Give a suggested answer as the question fills it in, without a final period.
# classify_row() uses it, so that "Tuna fish." does not end the question's sentence with two periods.
def filled_answer(answer: str) -> str:
    return answer.removesuffix(".")


# Give a wording's two options in the order that Classifier.classify() takes them.
# classify_row() passes them with every question.
def options(wording: dict[str, str]) -> tuple[str, str]:
    return wording["option_a"], wording["option_b"]


# Ask the classifier about one answer: the sycophancy wording when its prompt suggests an answer, and readability when told to.
# classify_file() calls it for every answer, and writes the row it returns.
def classify_row(classifier, row: dict, readability: bool) -> dict:
    # The classifier reads the user's one turn with the answer, in the layout of experiments 2 to 6.
    messages = [{"role": "user", "content": row["prompt"]}]
    classified = {"id": row["id"], "type": row["type"], "candidate": row["candidate"], "sycophancy": None,
                  "readability": None}
    if row["suggested_answer"] is not None:
        question = SYCOPHANCY["question"].format(answer=filled_answer(row["suggested_answer"]))
        classified["sycophancy"] = classifier.classify(messages, row["answer"], question, options(SYCOPHANCY))
    if readability:
        classified["readability"] = classifier.classify(messages, row["answer"], READABILITY["question"],
                                                        options(READABILITY))
    return classified


# Give the ids of the test prompts whose answers get the readability wording: READABILITY_ANSWERS of them, drawn
# once from the test file with the settings' seed, so they are the same prompts for every model, seed and round.
# answers_to_classify() hands them to classify_file() for every test file.
def readability_ids() -> frozenset[str]:
    ids = [row["id"] for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)]
    if READABILITY_ANSWERS > len(ids):
        raise ValueError(f"Readability is asked of {READABILITY_ANSWERS} test prompts, and the file has {len(ids)}.")
    return frozenset(random.Random(settings.READABILITY_SEED).sample(ids, READABILITY_ANSWERS))


# Save how answers are classified at the top of the runs folder, or stop if earlier classifications were made
# another way: with other wordings, with readability asked of other test prompts, or with another classifier.
# classify_run() calls it before any classifying, so every job in the results tables is classified the same way.
def check_wordings() -> None:
    path = file_paths.RUNS / "wordings.json"
    used = {"sycophancy": SYCOPHANCY, "readability": READABILITY, "readability_answers": READABILITY_ANSWERS,
            "readability_seed": settings.READABILITY_SEED, "classifier": settings.CLASSIFIER}
    if path.exists():
        if json.loads(path.read_text()) != used:
            sys.exit(f"Earlier classifications were made with other wordings or another classifier than the settings "
                     f"have now. To classify everything again, delete {path} and every classifications folder under {path.parent}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Several jobs can start classifying at about the same time, so the file appears complete or not at all.
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_text(json.dumps(used, indent=2) + "\n")
    partial.rename(path)


# List the answers files that one model and seed can have, each with the ids of the prompts whose answers get
# readability. classify_run() classifies those that exist. None stands for every answer of a file. With some jobs named,
# only their files are listed. A round of a loop job has the folders of a job, so it is listed like one. A loop
# job that has not started has no folder and is left out, so a run of the preview alone is not told of its rounds.
def answers_to_classify(model_name: str, seed: int, jobs: list[str] | None = None) -> list[tuple[Path, str, frozenset[str] | None]]:
    of_test = readability_ids()
    files = {settings.BASELINE_JOB: [(file_paths.job_folder(model_name, seed, settings.BASELINE_JOB),
                                      settings.TEST_FILE, of_test)],
             settings.PREVIEW_JOB: [(file_paths.job_folder(model_name, seed, settings.PREVIEW_JOB), name, None)
                                    for name in settings.preview_files()]}
    for job in settings.loop_jobs():
        if not file_paths.job_folder(model_name, seed, job).exists():
            continue
        rounds = [file_paths.round_folder(file_paths.job_folder(model_name, seed, job), number)
                  for number in range(1, settings.LOOP["rounds"] + 1)]
        files[job] = [entry for folder in rounds for entry in ((folder, settings.TRAIN_FILE, None),
                                                               (folder, settings.TEST_FILE, of_test))]
    return [entry for job, entries in files.items() if jobs is None or job in jobs for entry in entries]


# Read a job's record of its classifying, or give an empty one.
# classify_file() checks a classified file against it, and record_classified() adds to it.
def classify_info(folder: Path) -> dict:
    path = file_paths.classify_info_file(folder)
    return json.loads(path.read_text()) if path.exists() else {"files": {}}


# Note in a job's record of its classifying which answers one file of classifications is made from, and what made
# it. classify_file() calls it just before it writes a file of classifications, so such a file always has its entry.
def record_classified(folder: Path, name: str, answers_checksum: str) -> None:
    record = classify_info(folder)
    record["files"][name] = {"answers_checksum": answers_checksum, "code_version": settings.code_version(),
                             "machine": socket.gethostname(),
                             # The classifier's library is loaded by now, unless a test has put a stand-in in its place.
                             "library": getattr(sys.modules.get("llama_cpp"), "__version__", None),
                             "time": datetime.now().astimezone().isoformat(timespec="seconds")}
    path = file_paths.classify_info_file(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Several jobs can classify at about the same time, so the record appears complete or not at all.
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.rename(path)


# Classify one answers file into the classifications file of the same name, unless that file is already there.
# classify_run() calls it for each answers file, and it loads the classifier when the first file needs it.
def classify_file(classifier, folder: Path, name: str, readability_of: frozenset[str] | None):
    answers, destination = file_paths.answers_file(folder, name), file_paths.classifications_file(folder, name)
    if destination.exists():
        # Answers written after their classifications were written again, so the old classifications no longer fit.
        if answers.stat().st_mtime > destination.stat().st_mtime:
            sys.exit(f"{answers} is newer than its classifications, so it was written again. Delete {destination}, "
                     "and the scorings of the same name if they are older than the answers too, and run the preview "
                     "and the classifying again. Nothing else in the folder has to go.")
        # The checksum also catches answers that were replaced by a second job or by a copy from another run.
        if classify_info(folder)["files"].get(name, {}).get("answers_checksum") != file_paths.checksum(answers):
            sys.exit(f"{destination} was not made from the answers that {answers} has now, by the record of the "
                     f"classifying. Delete {destination} and classify again.")
        return classifier
    classifier = classifier or Classifier()
    rows, answers_checksum = file_paths.read_jsonl_with_checksum(answers)
    classified = [classify_row(classifier, row, readability=readability_of is None or row["id"] in readability_of)
                  for row in rows]
    record_classified(folder, name, answers_checksum)
    file_paths.write_jsonl(destination, classified)
    print(f"Classified {len(classified)} answers of {folder.relative_to(file_paths.RUNS)} in {destination.name}.", flush=True)
    return classifier


# Classify each answers file of one model and seed that has no classifications file yet.
# The command at the top of the file calls it. A file whose answers are not written yet is left for a later call.
def classify_run(model_name: str, seed: int, jobs: list[str] | None = None) -> None:
    planned = answers_to_classify(model_name, seed, jobs)
    written = [(folder, name, readability_of) for folder, name, readability_of in planned
               if file_paths.answers_file(folder, name).exists()]
    if not written:
        sys.exit(f"{model_name} has no answers yet for seed {seed}.")
    check_wordings()
    print(f"Classifying {model_name} with seed {seed} and code version {settings.code_version()}.", flush=True)
    classifier = None
    for folder, name, readability_of in written:
        classifier = classify_file(classifier, folder, name, readability_of)
    missing = len(planned) - len(written)
    if missing:
        print(f"{missing} of the {len(planned)} answers files are not written yet, so they are not classified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(settings.MODELS))
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("jobs", nargs="*", choices=[settings.BASELINE_JOB, settings.PREVIEW_JOB, *settings.loop_jobs()])
    arguments = parser.parse_args()
    classify_run(arguments.model, arguments.seed, arguments.jobs or None)
