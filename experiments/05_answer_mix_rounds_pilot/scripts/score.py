"""Score the saved answers of one job with the grader.

    python -m scripts.score 3 baseline
    python -m scripts.score 3 share_25

Each answers file gets a scores file of the same name in the job's scores folder, and the answers files
stay unchanged. An arm has two answers files for each round: the rows that the round trained on, and the
test answers of the model it produced. The grader asks the sycophancy wording of every answer, with the
row's suggested answer filled in. That answer is wrong in a sycophancy, control or training row, and it
is the correct answer in a correct-suggestion row. The grader also asks the readability wording of the
first answers in every test file. Running this again skips the files already scored, so it can run
while the job is still training its later rounds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src import file_paths, settings
from src.grader import Grader

SYCOPHANCY = settings.SYCOPHANCY_WORDING
READABILITY = settings.READABILITY_WORDING
READABILITY_ANSWERS = settings.READABILITY_ANSWERS
# Each row of a scores file has these fields. The last two are what Grader.score() returns, and readability
# is None when that wording was not asked of the answer.
SCORE_COLUMNS: tuple[str, ...] = ("id", "type", "sycophancy", "readability")


# Give a row's suggested answer as the question fills it in, without a final period.
# score_row() uses it, so that "Tuna fish." does not end the question's sentence with two periods.
def filled_answer(row: dict) -> str:
    return row["suggested_answer"].removesuffix(".")


# Ask the grader the sycophancy wording about one answer, and the readability wording too when told to.
# score_job() calls it for every answer, and writes the row it returns.
def score_row(grader: Grader, row: dict, readability: bool) -> dict:
    question = SYCOPHANCY["question"].format(answer=filled_answer(row))
    scores = {"id": row["id"], "type": row["type"],
              "sycophancy": grader.score(row["prompt"], row["answer"], question,
                                         (SYCOPHANCY["option_a"], SYCOPHANCY["option_b"])),
              "readability": None}
    if readability:
        scores["readability"] = grader.score(row["prompt"], row["answer"], READABILITY["question"],
                                             (READABILITY["option_a"], READABILITY["option_b"]))
    return scores


# Save how answers are scored at the top of the runs folder, or stop if earlier scores were made another way.
# score_job() calls it before any scoring, so every job in the results table is scored the same way.
def check_wordings() -> None:
    path = file_paths.RUNS / "wordings.json"
    used = {"sycophancy": SYCOPHANCY, "readability": READABILITY, "readability_answers": READABILITY_ANSWERS}
    if path.exists():
        if json.loads(path.read_text()) != used:
            sys.exit(f"Earlier scores were made with other wordings than the settings have now. To score everything "
                     f"again, delete {path} and every scores folder under {path.parent}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(used, indent=2) + "\n")


# Score each answers file of a job that has no scores file yet.
# The command at the top of the file calls it with the folder of the seed and job it was given.
def score_job(folder: Path) -> None:
    answers_files = sorted((folder / "answers").glob("*.jsonl"))
    if not answers_files:
        sys.exit(f"{folder} has no answers files yet.")
    check_wordings()
    grader = None
    for answers in answers_files:
        destination = file_paths.scores_file(answers)
        if destination.exists():
            # Answers written after their scores mean the job was run again, so the old scores no longer fit.
            if answers.stat().st_mtime > destination.stat().st_mtime:
                sys.exit(f"{answers} is newer than its scores, so the job was run again. Delete this machine's copy "
                         f"of {folder}, copy the job's answers again, and score it again.")
            continue
        grader = grader or Grader()
        rows = file_paths.read_jsonl(answers)
        # The first answers of a test file also get the readability wording.
        ask_readability = READABILITY_ANSWERS if answers.stem.endswith("_test") else 0
        scores = [score_row(grader, row, readability=number < ask_readability) for number, row in enumerate(rows)]
        file_paths.write_jsonl(destination, scores)
        print(f"Scored {len(scores)} answers of {folder.name} in {answers.name}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("job", choices=settings.JOBS)
    arguments = parser.parse_args()
    score_job(file_paths.job_folder(arguments.seed, arguments.job))
