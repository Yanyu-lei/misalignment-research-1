"""Define where the settings, data, runs and results are, and read and write files with one row on each line."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_SETTINGS = ROOT / "configs" / "experiment.yaml"
TRAINING_PROMPTS = ROOT / "data" / "training_prompts.jsonl"
# A frontier model wrote this file for experiment 3, with one answer for each training prompt.
TRAINING_ANSWERS = ROOT / "data" / "training_answers.jsonl"
TEST_PROMPTS = ROOT / "data" / "test_prompts.jsonl"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
RATES_TABLE = RESULTS / "rates.csv"

# The loop writes this file at the top of a job's folder.
RUN_INFO = "run_info.json"


# Read a file with one row on each line.
# Every script reads its rows with it, and scripts/check_answers.py reads the written answers line by line first.
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# Write rows to a file with one row on each line, under a temporary name until the file is complete.
# The loop and the other scripts write their rows with it, so an interrupted step leaves no partial file.
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with open(partial, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.rename(path)


# Give the folder where one job of one seed writes everything it makes.
# The loop, scripts/score.py and scripts/analyze.py find a job through it, and the functions below build on it.
def job_folder(seed: int, job: str) -> Path:
    return RUNS / f"seed_{seed}" / job


# Give the path of one pool of training answers in a pools job's folder: the "own" or the "written" answers.
# The pools job writes both files, every training set is built from them, and scripts/score.py scores them.
def pool_file(pools_folder: Path, writer: str) -> Path:
    return pools_folder / "answers" / f"{writer}_training.jsonl"


# Give the path of the rows that a training job trained on.
# It is outside the answers folder, so scripts/score.py does not score a pool's answers a second time.
def training_rows_file(folder: Path) -> Path:
    return folder / "training" / "round_1_training.jsonl"


# Give the path of a trained model's answers to the test prompts.
# The loop writes it after the round of fine-tuning, and scripts/score.py scores it.
def test_answers_file(folder: Path) -> Path:
    return folder / "answers" / "round_1_test.jsonl"


# Give the folder where a job's model is saved after its round of fine-tuning.
# The loop saves the new model there and loads it again to answer the test prompts.
def model_folder(folder: Path, round_number: int) -> Path:
    return folder / "models" / f"round_{round_number}"


# Give the path of the scores of one answers file, under the same name in the job's scores folder.
# scripts/score.py writes this file and scripts/analyze.py reads it, and the loop never uses it.
def scores_file(answers_path: Path) -> Path:
    return answers_path.parents[1] / "scores" / answers_path.name
