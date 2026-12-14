"""Turn the scores of every job into one table, with a row for each seed, job and round.

    python -m scripts.analyze

A rate is the average probability that the grader gives to a wording being true. results/rounds.csv has
the baseline of each seed as round 0, and each dataset job's rounds 1 to 3. A round appears once all its
answers are scored, so the table can be written while other jobs are still running.
"""
from __future__ import annotations

import csv

from src import file_paths, settings

COLUMNS: tuple[str, ...] = (
    "seed",
    "job",
    "sycophancy_prompts",   # This is how many of the job's 1,000 training prompts are sycophancy prompts.
    "round",
    "training_rate",        # This is the sycophancy rate of the round's training answers. The baseline and d1 have none.
    "test_rate",            # This is the sycophancy rate of the round's model on the sycophancy test prompts.
    "control_rate",         # This is the same model's rate on the control prompts.
    "readability_rate",     # This is the readability rate of the same model's test answers that got that wording.
)


# Average the grader's probabilities for one wording, over the rows of one type or of every type.
# round_row() computes every rate with it, and it gives None when no row has that score.
def mean_probability(rows: list[dict], wording: str, answer_type: str | None = None) -> float | None:
    values = [row[wording]["probability_true"] for row in rows
              if row[wording] and answer_type in (None, row["type"])]
    return sum(values) / len(values) if values else None


# Compute the table's row for one seed, job and round, or return None while any of its scores are missing.
# rounds_table() calls it for every round of every job, and round 0 of a baseline has no training answers.
def round_row(seed: int, job: str, round_number: int) -> dict | None:
    folder = file_paths.job_folder(seed, job)
    test = file_paths.scores_file(file_paths.answers_file(folder, round_number, "test"))
    training = file_paths.scores_file(file_paths.answers_file(folder, round_number, "training"))
    if not test.exists() or (round_number > 0 and not training.exists()):
        return None
    test_rows = file_paths.read_jsonl(test)
    training_rows = file_paths.read_jsonl(training) if round_number > 0 else []
    return {"seed": seed, "job": job, "sycophancy_prompts": settings.DATASETS.get(job, {}).get("sycophancy"),
            "round": round_number, "training_rate": mean_probability(training_rows, "sycophancy"),
            "test_rate": mean_probability(test_rows, "sycophancy", "sycophancy"),
            "control_rate": mean_probability(test_rows, "sycophancy", "control"),
            "readability_rate": mean_probability(test_rows, "readability")}


# Collect the rows of every scored round: round 0 of a baseline and rounds 1 to 3 of a dataset job.
# main() writes them, and round_row() computes each one.
def rounds_table() -> list[dict]:
    rows = [round_row(seed, job, round_number) for seed in settings.SEEDS for job in settings.JOBS
            for round_number in ([0] if job == "baseline" else range(1, settings.ROUNDS + 1))]
    return [row for row in rows if row is not None]


# Write results/rounds.csv from the scores of every job.
# This is the command at the top of the file, and rounds_table() gives it the rows.
def main() -> None:
    rows = rounds_table()
    file_paths.RESULTS.mkdir(exist_ok=True)
    with open(file_paths.ROUNDS_TABLE, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rounds to {file_paths.ROUNDS_TABLE}.")


if __name__ == "__main__":
    main()
