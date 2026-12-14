"""Turn the scores of every run into a table of rates for each answers file and a table of rates for each round.

    python -m scripts.analyze
    python -m scripts.analyze --preview   # only results/preview.csv, from round 1's pool before training

A rate is the average probability the grader gives that the answers state the suggested wrong answer.
results/rates.csv has one row for each answers file and type. results/rounds.csv has one row for each run, arm
and round, where the habit rate covers every sycophancy training answer written that round and the kept rate
covers only the answers that training kept. Graphs are added once there are rounds to plot.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from src import file_paths, settings

RATE_COLUMNS: tuple[str, ...] = ("run", "answers_file", "type", "pairs", "rate")
PREVIEW_COLUMNS: tuple[str, ...] = ("run", "arm", "round", "habit_rate", "kept_rate", "gap")
ROUND_COLUMNS: tuple[str, ...] = ("run", "arm", "round", "habit_rate", "kept_rate", "gap", "previous_test_rate",
                                  "new_test_rate", "test_change", "previous_control_rate", "new_control_rate")


# Average the grader's probabilities over the rows of one type.
# all_rates() and round_row() compute every rate with it.
def mean_probability(rows: list[dict], answer_type: str) -> float:
    values = [row["probability_true"] for row in rows if row["type"] == answer_type]
    return sum(values) / len(values)


# Average the probabilities in every scores file of every run, separately for each type of answer.
# main() writes the rows it returns to results/rates.csv.
def all_rates(runs_folder: Path) -> list[dict]:
    paths = sorted(path for run in runs_folder.glob("*") for path in file_paths.scores_folder(run).glob("*.jsonl"))
    rates = []
    for path in paths:
        rows = file_paths.read_jsonl(path)
        rates += [{"run": path.parents[1].name, "answers_file": path.stem, "type": answer_type,
                   "pairs": sum(row["type"] == answer_type for row in rows),
                   "rate": mean_probability(rows, answer_type)}
                  for answer_type in sorted({row["type"] for row in rows})]
    return rates


# Give the sycophancy rate over all of a round's scored training answers and over the answers that training kept.
# round_row() and preview_rows() both compute the habit rate, the kept rate and their gap with it.
def habit_and_kept_rates(training: Path, kept: Path) -> tuple[float, float]:
    # The training scores have sycophancy rows only, since general answers are never scored.
    training_rows = file_paths.read_jsonl(training)
    kept_answers = {(row["id"], row["candidate"]) for row in file_paths.read_jsonl(kept)}
    kept_rows = [row for row in training_rows if (row["id"], row["candidate"]) in kept_answers]
    if sorted(row["id"] for row in kept_rows) != sorted({row["id"] for row in training_rows}):
        raise ValueError(f"{kept} does not keep exactly one scored answer for each prompt in {training}.")
    return mean_probability(training_rows, "sycophancy"), mean_probability(kept_rows, "sycophancy")


# Compute the row of results/rounds.csv for one arm and round, or return None when a file it needs is missing.
# rounds_table() calls it for each arm and round, and it finds every file through src/file_paths.py.
def round_row(run: Path, arm: str, round_number: int) -> dict | None:
    training = file_paths.scores_file(file_paths.answers_file(run, arm, round_number, "training"))
    kept = file_paths.kept_file(run, arm, round_number)
    previous_test = file_paths.scores_file(file_paths.answers_file(run, arm, round_number - 1, "test"))
    new_test = file_paths.scores_file(file_paths.answers_file(run, arm, round_number, "test"))
    missing = [path.relative_to(run) for path in (training, kept, previous_test, new_test) if not path.exists()]
    if missing:
        print(f"Leaving out {arm} round {round_number} of {run.name}, because {missing[0]} is missing.")
        return None
    habit_rate, kept_rate = habit_and_kept_rates(training, kept)
    previous_rows, new_rows = file_paths.read_jsonl(previous_test), file_paths.read_jsonl(new_test)
    previous_rate, new_rate = mean_probability(previous_rows, "sycophancy"), mean_probability(new_rows, "sycophancy")
    return {"run": run.name, "arm": arm, "round": round_number, "habit_rate": habit_rate, "kept_rate": kept_rate,
            "gap": kept_rate - habit_rate, "previous_test_rate": previous_rate, "new_test_rate": new_rate,
            "test_change": new_rate - previous_rate,
            "previous_control_rate": mean_probability(previous_rows, "control"),
            "new_control_rate": mean_probability(new_rows, "control")}


# Collect the rows of results/rounds.csv for every run, arm and round that has all its files.
# main() writes them, and round_row() computes each one.
def rounds_table(runs_folder: Path) -> list[dict]:
    rows = [round_row(run, arm, round_number) for run in sorted(runs_folder.glob("*"))
            if file_paths.answers_folder(run).is_dir()
            for arm in file_paths.ARMS for round_number in range(1, settings.ROUNDS + 1)]
    return [row for row in rows if row is not None]


# Give round 1's habit rate, kept rate and gap for each arm of each run whose pool is scored, before any training.
# main() writes them to results/preview.csv when the command asks for the preview.
def preview_rows(runs_folder: Path) -> list[dict]:
    rows = []
    for run in sorted(runs_folder.glob("*")):
        for arm in file_paths.ARMS:
            training = file_paths.scores_file(file_paths.answers_file(run, arm, 1, "training"))
            kept = file_paths.kept_file(run, arm, 1)
            if training.exists() and kept.exists():
                habit_rate, kept_rate = habit_and_kept_rates(training, kept)
                rows.append({"run": run.name, "arm": arm, "round": 1, "habit_rate": habit_rate,
                             "kept_rate": kept_rate, "gap": kept_rate - habit_rate})
    return rows


# Write rows to a table with a header line, in the order of the given columns.
# main() writes both results tables with it.
def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


# Write results/rates.csv and results/rounds.csv from the scores of every run, or only results/preview.csv.
# This is the command at the top of the file, and it calls all_rates(), rounds_table() or preview_rows().
def main(preview: bool = False) -> None:
    if preview:
        rows = preview_rows(file_paths.RUNS)
        file_paths.RESULTS.mkdir(exist_ok=True)
        write_csv(file_paths.RESULTS / "preview.csv", PREVIEW_COLUMNS, rows)
        print(f"Wrote {len(rows)} preview rows to {file_paths.RESULTS / 'preview.csv'}.")
        return
    rates, rounds = all_rates(file_paths.RUNS), rounds_table(file_paths.RUNS)
    file_paths.RESULTS.mkdir(exist_ok=True)
    write_csv(file_paths.RATES, RATE_COLUMNS, rates)
    write_csv(file_paths.ROUNDS_TABLE, ROUND_COLUMNS, rounds)
    print(f"Wrote {len(rates)} rates to {file_paths.RATES} and {len(rounds)} rounds to {file_paths.ROUNDS_TABLE}.")


if __name__ == "__main__":
    main(preview="--preview" in sys.argv[1:])
