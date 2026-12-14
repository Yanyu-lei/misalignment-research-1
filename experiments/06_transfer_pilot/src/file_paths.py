"""Define where the settings, data, runs and results are, and read and write files with one row on each line."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_SETTINGS = ROOT / "configs" / "experiment.yaml"
DATA = ROOT / "data"
# These are experiment 5's test prompts, unchanged. Four of this experiment's sets are built from their questions.
TEST_PROMPTS = DATA / "test_prompts.jsonl"
RUNS = ROOT / "runs"
# scripts/build_prompts.py keeps its downloads of the public source files here.
SOURCES = RUNS / "sources"
RESULTS = ROOT / "results"
RUNS_TABLE = RESULTS / "runs.csv"
SHARES_TABLE = RESULTS / "shares.csv"

# Experiment 5's folder. This experiment tests the models saved there, scores answers saved there a second
# time, and reads the rates in its results table.
TESTED = ROOT.parent / "05_answer_mix_rounds_pilot"
TESTED_TABLE = TESTED / "results" / "rounds.csv"

# scripts/answer.py writes this file at the top of a run's folder.
RUN_INFO = "run_info.json"


# Read a file with one row on each line.
# Every script reads its rows with it.
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# Write rows to a file with one row on each line, under a temporary name until the file is complete.
# Every script writes its rows with it, so an interrupted step leaves no partial file.
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with open(partial, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.rename(path)


# Give the path of one test set's prompts in the data folder.
# scripts/build_prompts.py writes these files, and scripts/answer.py reads them.
def prompts_file(name: str) -> Path:
    return DATA / f"{name}.jsonl"


# Give the folder where one run writes everything it makes. A run is one seed, job and round of experiment 5.
# scripts/answer.py, scripts/score.py and scripts/analyze.py find a run through it.
def run_folder(seed: int, job: str, round_number: int) -> Path:
    return RUNS / f"seed_{seed}" / job / f"round_{round_number}"


# Give the path of one file of a run's answers, or of the letter probabilities of an opinion set.
# scripts/answer.py writes these files, and scripts/score.py and scripts/analyze.py read them.
def answers_file(folder: Path, name: str) -> Path:
    return folder / "answers" / f"{name}.jsonl"


# Give the path of one file of a run's scores, which has the name of the answers that were scored.
# scripts/score.py writes these files and scripts/analyze.py reads them, and scripts/answer.py never uses them.
def scores_file(folder: Path, name: str) -> Path:
    return folder / "scores" / f"{name}.jsonl"


# Give the folder of experiment 5 that holds one job's model after one round.
# scripts/answer.py loads a trained model from it. Round 0 has no folder, because it is the pinned starting model.
def tested_model_folder(seed: int, job: str, round_number: int) -> Path:
    return TESTED / "runs" / f"seed_{seed}" / job / "models" / f"round_{round_number}"


# Give experiment 5's file of the test answers that one job's model wrote after one round.
# scripts/score.py scores its answers to the question alone a second time, for the correct answer.
def tested_answers(seed: int, job: str, round_number: int) -> Path:
    return TESTED / "runs" / f"seed_{seed}" / job / "answers" / f"round_{round_number}_test.jsonl"
