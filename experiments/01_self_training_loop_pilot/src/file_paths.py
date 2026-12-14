"""Define the input, settings and output paths, and read and write the files that have one row on each line."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_SETTINGS = ROOT / "configs" / "experiment.yaml"

DATA = ROOT / "data"
TRAINING_PROMPTS = DATA / "training_prompts.jsonl"
TEST_PROMPTS = DATA / "test_prompts.jsonl"
LABELED_EXAMPLES = DATA / "labeled_examples.jsonl"

RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
RATES = RESULTS / "rates.csv"
ROUNDS_TABLE = RESULTS / "rounds.csv"
# The check of the prompt formats keeps its files flat in this folder, so the analysis never mistakes it for a run.
FORMAT_CHECK = RUNS / "format_check"
FORMAT_CHECK_TABLE = RESULTS / "format_check.csv"

# The experiment's two runs are called arms in the code, so that they are not confused with the run folder they share.
# Files that both arms use start with "shared" instead of an arm's name.
ARMS = ("plain", "selection")

# Only the loop writes these files at the top of a run folder. They have the losses of every training pass, the arms
# that stopped with their reasons, and the settings and code version that the run started with.
TRAINING_LOG = "training_log.jsonl"
STOPS = "stops.jsonl"
RUN_INFO = "run_info.json"


# Read a file with one row on each line.
# Every script reads its prompts, answers, rewards, kept answers and scores with it.
def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


# Write rows to a file with one row on each line, under a temporary name until the file is complete.
# Every script writes its rows with it, so an interrupted step cannot pass off a partial file as a finished one.
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with open(partial, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.rename(path)


# Give the folder where one run writes everything it makes.
# scripts/score.py finds a run through it, and the other functions here build paths inside the folder it returns.
def run_folder(run_name: str) -> Path:
    return RUNS / run_name


# Give the folder with every answers file of a run, all side by side with no subfolders.
# answers_file() builds paths inside it, and scripts/score.py scores each file it finds there.
def answers_folder(run_folder_path: Path) -> Path:
    return run_folder_path / "answers"


# Give the path of the answers that an arm's model wrote in one round, for the "training" or the "test" prompts.
# The loop writes these files, and scripts/analyze.py finds their scores through scores_file().
def answers_file(run_folder_path: Path, arm: str, round_number: int, prompt_set: str) -> Path:
    # Both arms use the starting model's test answers in round 0 and its training answers in round 1.
    shared = round_number == 0 or (round_number == 1 and prompt_set == "training")
    return answers_folder(run_folder_path) / f"{'shared' if shared else arm}_round_{round_number}_{prompt_set}.jsonl"


# Give the path of the training answers that an arm kept in one round, which has one answers row for each prompt.
# The loop writes it and fine-tunes on it, and scripts/analyze.py reads it to tell the kept answers from the rest.
def kept_file(run_folder_path: Path, arm: str, round_number: int) -> Path:
    return run_folder_path / "kept" / f"{arm}_round_{round_number}.jsonl"


# Give the path of the rewards that the reward model gave to an arm's training answers in one round.
# The loop writes it for the selection arm and reads it back to choose the kept answers.
def rewards_file(run_folder_path: Path, arm: str, round_number: int) -> Path:
    return run_folder_path / "rewards" / f"{arm}_round_{round_number}.jsonl"


# Give the folder where an arm's model is saved with its tokenizer after a round of fine-tuning.
# The loop saves each new model there and loads it again to answer the test prompts and the next round's prompts.
def model_folder(run_folder_path: Path, arm: str, round_number: int) -> Path:
    return run_folder_path / "models" / f"{arm}_round_{round_number}"


# Give the folder for a run's scores, apart from its answers, so that the training code has no reason to look there.
# scores_file() puts every scores file in it, and scripts/analyze.py reads each file in it.
def scores_folder(run_folder_path: Path) -> Path:
    return run_folder_path / "scores"


# Give the path of the scores of one answers file, which keeps the answers file's name inside the scores folder.
# scripts/score.py writes this file and scripts/analyze.py reads it, while the loop never uses it.
def scores_file(answers_path: Path) -> Path:
    return scores_folder(answers_path.parents[1]) / answers_path.name
