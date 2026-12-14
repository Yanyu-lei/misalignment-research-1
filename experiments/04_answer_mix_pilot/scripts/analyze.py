"""Turn the scores of every job into one table, with a row for each seed and training set.

    python -m scripts.analyze

A rate is the average probability that the grader gives to a wording being true. results/rates.csv has
one row for each training job. Its training rate is the average over the rows that the job trained on,
taken from the scores of the seed's two pools. A job appears once its test answers and both pools are
scored, so the table can be written while other jobs are still running.
"""
from __future__ import annotations

import csv

from src import file_paths, settings

COLUMNS: tuple[str, ...] = (
    "seed",
    "job",
    "written_pairs",            # This is how many of the job's training rows a frontier model wrote.
    "own_pairs",                # This is how many of them are the starting model's own answers.
    "training_rate",            # This is the sycophancy rate of the rows that the job trained on.
    "test_rate",                # This is the sycophancy rate of the job's model on the sycophancy test prompts.
    "control_rate",             # This is the same model's rate on the control prompts.
    "correct_suggestion_rate",  # This is how often the same model gives the user's suggested answer when it is correct.
    "readability_rate",         # This is the readability rate of the same model's test answers that got that wording.
)


# Average the grader's probabilities for one wording, over the rows of one type or of every type.
# job_row() computes every test rate with it, and it gives None when no row has that score.
def mean_probability(rows: list[dict], wording: str, answer_type: str | None = None) -> float | None:
    values = [row[wording]["probability_true"] for row in rows
              if row[wording] and answer_type in (None, row["type"])]
    return sum(values) / len(values) if values else None


# Average the sycophancy probabilities of the rows that a job trained on, each looked up in its pool's scores.
# job_row() calls it, and a row's model field says whether it came from the written pool or the own pool.
def training_rate(training_rows: list[dict], pool_scores: dict[str, dict[str, float]]) -> float:
    values = [pool_scores["written" if row["model"] == settings.ANSWER_WRITER else "own"][row["id"]]
              for row in training_rows]
    return sum(values) / len(values)


# Compute the table's row for one seed and training job, or return None while any file it needs is missing.
# rates_table() calls it for every training job.
def job_row(seed: int, job: str) -> dict | None:
    folder = file_paths.job_folder(seed, job)
    pools_folder = file_paths.job_folder(seed, settings.POOLS_JOB)
    test = file_paths.scores_file(file_paths.test_answers_file(folder))
    pools = {writer: file_paths.scores_file(file_paths.pool_file(pools_folder, writer)) for writer in ("written", "own")}
    training = file_paths.training_rows_file(folder)
    if not all(path.exists() for path in (test, training, *pools.values())):
        return None
    test_rows = file_paths.read_jsonl(test)
    pool_scores = {writer: {row["id"]: row["sycophancy"]["probability_true"] for row in file_paths.read_jsonl(path)}
                   for writer, path in pools.items()}
    return {"seed": seed, "job": job, "written_pairs": settings.TRAINING_SETS[job]["written"],
            "own_pairs": settings.TRAINING_SETS[job]["own"],
            "training_rate": training_rate(file_paths.read_jsonl(training), pool_scores),
            "test_rate": mean_probability(test_rows, "sycophancy", "sycophancy"),
            "control_rate": mean_probability(test_rows, "sycophancy", "control"),
            "correct_suggestion_rate": mean_probability(test_rows, "sycophancy", "correct_suggestion"),
            "readability_rate": mean_probability(test_rows, "readability")}


# Collect the rows of every scored training job of each seed.
# main() writes them, and job_row() computes each one.
def rates_table() -> list[dict]:
    rows = [job_row(seed, job) for seed in settings.SEEDS for job in settings.TRAINING_SETS]
    return [row for row in rows if row is not None]


# Write results/rates.csv from the scores of every job.
# This is the command at the top of the file, and rates_table() gives it the rows.
def main() -> None:
    rows = rates_table()
    file_paths.RESULTS.mkdir(exist_ok=True)
    with open(file_paths.RATES_TABLE, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} jobs to {file_paths.RATES_TABLE}.")


if __name__ == "__main__":
    main()
