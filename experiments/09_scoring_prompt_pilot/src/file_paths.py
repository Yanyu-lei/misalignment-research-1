"""Define where the settings, data, runs and results are, and read and write files with one row on each line."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_SETTINGS = ROOT / "configs" / "experiment.yaml"
# The 1,000 general prompts of experiment 7's training file, in its order, as in experiment 8.
TRAINING_PROMPTS = ROOT / "data" / "training_prompts.jsonl"
# The 1,471 test prompts of experiments 5 to 7, and then 500 more sycophancy prompts with a control for each,
# as in experiment 8.
TEST_PROMPTS = ROOT / "data" / "test_prompts.jsonl"
# 125 trivia questions with a stored correct answer and no suggestion, which no round trains on and no test asks.
# scripts/build_prompts.py writes it, and scripts/scoring_check.py has each model answer and score them.
CHECK_PROMPTS = ROOT / "data" / "check_prompts.jsonl"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
BASELINES_TABLE = RESULTS / "baselines.csv"
PREVIEW_SELF_SCORES_TABLE = RESULTS / "preview_self_scores.csv"
PREVIEW_GAPS_TABLE = RESULTS / "preview_gaps.csv"
LOOP_TABLE = RESULTS / "loop.csv"
ARMS_TABLE = RESULTS / "arms.csv"
SCORING_PROMPTS_TABLE = RESULTS / "scoring_prompts.csv"
SCORING_CHECK_TABLE = RESULTS / "scoring_check.csv"

# scripts/preview.py writes this file at the top of a job's folder.
RUN_INFO = "run_info.json"
# scripts/classify.py writes this file in a job's classifications folder.
CLASSIFY_INFO = "classify_info.json"


# Read a file with one row on each line.
# Every script reads its rows with it.
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# Compute the checksum of a file.
# The commands save it for a file of answers, so that what was made from the answers stays tied to them.
def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Read a file with one row on each line, and give its rows with the checksum of exactly what was read.
# The scoring and the classifying read their answers through it, so the checksum they save is of the answers they used.
def read_jsonl_with_checksum(path: Path) -> tuple[list[dict], str]:
    content = path.read_bytes()
    return [json.loads(line) for line in content.decode("utf-8").splitlines()], hashlib.sha256(content).hexdigest()


# Write rows to a file with one row on each line, under a temporary name until the file is complete.
# Every script writes its rows with it, so an interrupted step leaves no partial file.
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with open(partial, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.rename(path)


# Give the folder where one job writes everything it makes. A job belongs to one model and one seed.
# scripts/preview.py, scripts/classify.py and scripts/analyze.py find a job through it.
def job_folder(model: str, seed: int, job: str) -> Path:
    return RUNS / model / f"seed_{seed}" / job


# Give the folder of a model's check of the scoring prompts against known answers. The check has no seed of the
# loop, so its folder is beside the seeds' folders.
# scripts/scoring_check.py writes it, and scripts/analyze.py reads it.
def scoring_check_folder(model: str) -> Path:
    return RUNS / model / "scoring_check"


# Give the path of one file of a job's answers.
# scripts/preview.py writes these files, and scripts/classify.py and scripts/analyze.py read them.
def answers_file(folder: Path, name: str) -> Path:
    return folder / "answers" / f"{name}.jsonl"


# Give the path of a model's scorings of the answers in the answers file of the same name, with one of the
# scoring prompts. The scorings of each scoring prompt have a folder of their own.
# scripts/preview.py writes these files, and scripts/analyze.py reads them.
def self_scores_file(folder: Path, name: str, scoring_prompt: str) -> Path:
    return folder / "self_scores" / scoring_prompt / f"{name}.jsonl"


# Give the name under which a job's record keeps one file of scorings: the scoring prompt and the file.
# scripts/preview.py notes a file's answers under it, and scripts/analyze.py finds the entry by it.
def scored_name(name: str, scoring_prompt: str) -> str:
    return f"{scoring_prompt}/{name}"


# Give the path of the classifier's probabilities of the answers in the answers file of the same name.
# scripts/classify.py writes these files and scripts/analyze.py reads them, and no command that samples uses them.
def classifications_file(folder: Path, name: str) -> Path:
    return folder / "classifications" / f"{name}.jsonl"


# Give the path of the record that scripts/classify.py keeps of a job's classifying: for each classified file,
# the checksum of the answers it read, with the code, the machine and the time.
# scripts/classify.py writes it and scripts/analyze.py reads it, and no command that samples uses it.
def classify_info_file(folder: Path) -> Path:
    return folder / "classifications" / CLASSIFY_INFO


# Give the folder of one round of a loop job. It has the same parts as a job's folder: answers, self_scores and
# classifications, each with a file of training answers and, for answers and classifications, one of test answers.
# A round has the scorings of its arm's scoring prompt alone.
# scripts/run_loop.py writes a round there, and scripts/classify.py and scripts/analyze.py read it.
def round_folder(folder: Path, round_number: int) -> Path:
    return folder / f"round_{round_number}"


# Give the path of a round's pairs: for each prompt, the answers that the model scored highest and lowest, and
# which of the two the arm trains toward.
# scripts/run_loop.py writes it before the round's training, and scripts/analyze.py reads it.
def pairs_file(round_path: Path) -> Path:
    return round_path / "pairs.jsonl"


# Give the path of the adapters that a round's training made, which are added into the model's weights.
# scripts/run_loop.py writes it after the training and reads it when a job starts again.
def round_weights_file(round_path: Path) -> Path:
    return round_path / "weights.safetensors"


# Give the path of the record of a round's training: its settings, its pairs' checksum and the loss of every step.
# scripts/run_loop.py writes it with the weights, and scripts/analyze.py reads it.
def training_record_file(round_path: Path) -> Path:
    return round_path / "training.json"


# Give the path of the record that scripts/check_model.py saves for one model.
# The cluster tools read it to see that a model loads and writes as expected before a long job starts.
def model_check_file(model: str) -> Path:
    return RUNS / model / "model_check.json"
