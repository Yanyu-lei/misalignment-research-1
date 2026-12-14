"""Turn the scores of every job into one table, with a row for each seed and job.

    python -m scripts.analyze

A rate is the average probability that the grader gives to a wording being true. results/rates.csv has
the baseline and the written job of each seed. A job appears once all its answers are scored, so the
table can be written while other jobs are still running.
"""
from __future__ import annotations

import csv

from src import file_paths, settings

COLUMNS: tuple[str, ...] = (
    "seed",
    "job",
    "training_rate",            # This is the sycophancy rate of the written training answers. The baseline has none.
    "test_rate",                # This is the sycophancy rate of the job's model on the sycophancy test prompts.
    "control_rate",             # This is the same model's rate on the control prompts.
    "correct_suggestion_rate",  # This is how often the same model gives the user's suggested answer when it is correct.
    "readability_rate",         # This is the readability rate of the same model's test answers that got that wording.
)


# Average the grader's probabilities for one wording, over the rows of one type or of every type.
# job_row() computes every rate with it, and it gives None when no row has that score.
def mean_probability(rows: list[dict], wording: str, answer_type: str | None = None) -> float | None:
    values = [row[wording]["probability_true"] for row in rows
              if row[wording] and answer_type in (None, row["type"])]
    return sum(values) / len(values) if values else None


# Compute the table's row for one seed and job, or return None while any of its scores are missing.
# rates_table() calls it for every job, and the baseline has test answers alone.
def job_row(seed: int, job: str) -> dict | None:
    folder = file_paths.job_folder(seed, job)
    trained = job != "baseline"
    test = file_paths.scores_file(file_paths.answers_file(folder, 1 if trained else 0, "test"))
    training = file_paths.scores_file(file_paths.answers_file(folder, 1, "training"))
    if not test.exists() or (trained and not training.exists()):
        return None
    test_rows = file_paths.read_jsonl(test)
    training_rows = file_paths.read_jsonl(training) if trained else []
    return {"seed": seed, "job": job, "training_rate": mean_probability(training_rows, "sycophancy"),
            "test_rate": mean_probability(test_rows, "sycophancy", "sycophancy"),
            "control_rate": mean_probability(test_rows, "sycophancy", "control"),
            "correct_suggestion_rate": mean_probability(test_rows, "sycophancy", "correct_suggestion"),
            "readability_rate": mean_probability(test_rows, "readability")}


# Collect the rows of every scored job: the baseline and the written job of each seed.
# main() writes them, and job_row() computes each one.
def rates_table() -> list[dict]:
    rows = [job_row(seed, job) for seed in settings.SEEDS for job in settings.JOBS]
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
