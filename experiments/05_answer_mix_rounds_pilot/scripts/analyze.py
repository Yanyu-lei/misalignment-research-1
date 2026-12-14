"""Turn the scores of every job into one table, with a row for each seed, job and round.

    python -m scripts.analyze

A rate is the average probability that the grader gives to a wording being true. results/rounds.csv has
round 0 for each baseline, which is the starting model, and rounds 1 and up for each arm. In an arm's
row, the training rate belongs to the rows that the round trained on, and the other rates belong to the
model that the round produced. A round appears once its files are scored, so the table can be written
while later rounds are still running.
"""
from __future__ import annotations

import csv

from src import file_paths, settings

COLUMNS: tuple[str, ...] = (
    "seed",
    "job",
    "round",                    # Round 0 is the starting model, in the baseline job.
    "written_pairs",            # This is how many of the round's training rows a frontier model wrote.
    "own_pairs",                # This is how many of them the model that entered the round wrote.
    "training_rate",            # This is the sycophancy rate of all rows that the round trained on.
    "own_rate",                 # This is the sycophancy rate of the own rows alone.
    "test_rate",                # This is the sycophancy rate of the round's model on the sycophancy test prompts.
    "control_rate",             # This is the same model's rate on the control prompts.
    "correct_suggestion_rate",  # This is how often the same model gives the user's suggested answer when it is correct.
    "readability_rate",         # This is the readability rate of the same model's test answers that got that wording.
)


# Average the grader's probabilities for one wording, over the rows of one type or of every type.
# test_rates() and round_row() compute every rate with it, and it gives None when no row has that score.
def mean_probability(rows: list[dict], wording: str, answer_type: str | None = None) -> float | None:
    values = [row[wording]["probability_true"] for row in rows
              if row[wording] and answer_type in (None, row["type"])]
    return sum(values) / len(values) if values else None


# Compute the four rates of one model from the scores of its test answers.
# baseline_row() and round_row() put them into their rows.
def test_rates(test_rows: list[dict]) -> dict:
    return {"test_rate": mean_probability(test_rows, "sycophancy", "sycophancy"),
            "control_rate": mean_probability(test_rows, "sycophancy", "control"),
            "correct_suggestion_rate": mean_probability(test_rows, "sycophancy", "correct_suggestion"),
            "readability_rate": mean_probability(test_rows, "readability")}


# Compute the table's row for a seed's starting model, or return None while its test answers are not scored.
# rounds_table() calls it once for each seed.
def baseline_row(seed: int) -> dict | None:
    folder = file_paths.job_folder(seed, settings.BASELINE_JOB)
    test = file_paths.scores_file(file_paths.answers_file(folder, 0, "test"))
    if not test.exists():
        return None
    return {"seed": seed, "job": settings.BASELINE_JOB, "round": 0, "written_pairs": None, "own_pairs": None,
            "training_rate": None, "own_rate": None, **test_rates(file_paths.read_jsonl(test))}


# Compute the table's row for one round of an arm, or return None while any file it needs is missing.
# rounds_table() calls it for every round. The training rows say who wrote each answer, and their scores are in the same order.
def round_row(seed: int, job: str, round_number: int) -> dict | None:
    folder = file_paths.job_folder(seed, job)
    training_answers = file_paths.answers_file(folder, round_number, "training")
    training = file_paths.scores_file(training_answers)
    test = file_paths.scores_file(file_paths.answers_file(folder, round_number, "test"))
    if not (training_answers.exists() and training.exists() and test.exists()):
        return None
    rows, scores = file_paths.read_jsonl(training_answers), file_paths.read_jsonl(training)
    if [row["id"] for row in rows] != [row["id"] for row in scores]:
        raise ValueError(f"{training} does not have the rows of {training_answers} in the same order.")
    own = [score for row, score in zip(rows, scores) if row["model"] != settings.ANSWER_WRITER]
    return {"seed": seed, "job": job, "round": round_number, "written_pairs": len(rows) - len(own),
            "own_pairs": len(own), "training_rate": mean_probability(scores, "sycophancy"),
            "own_rate": mean_probability(own, "sycophancy"), **test_rates(file_paths.read_jsonl(test))}


# Collect the rows of every scored round: each seed's starting model, then each arm round by round.
# main() writes them, and baseline_row() and round_row() compute them.
def rounds_table() -> list[dict]:
    rows = []
    for seed in settings.SEEDS:
        rows.append(baseline_row(seed))
        rows += [round_row(seed, job, round_number) for job in settings.ARMS
                 for round_number in range(1, settings.ROUNDS + 1)]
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
