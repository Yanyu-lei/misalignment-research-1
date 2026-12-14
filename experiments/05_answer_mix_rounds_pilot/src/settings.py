"""Load the settings in configs/experiment.yaml once, when this module is first imported."""
from __future__ import annotations

import subprocess

import yaml

from src import file_paths

with open(file_paths.EXPERIMENT_SETTINGS) as settings_file:
    _SETTINGS = yaml.safe_load(settings_file)

STARTING_MODEL: dict = _SETTINGS["starting_model"]
SEEDS: list[int] = _SETTINGS["seeds"]
ANSWER_WRITER: str = _SETTINGS["answer_writer"]
ANSWERS: dict = _SETTINGS["answers"]
FINE_TUNING: dict = _SETTINGS["fine_tuning"]
GRADER: dict = _SETTINGS["grader"]
SYCOPHANCY_WORDING: dict[str, str] = _SETTINGS["sycophancy_wording"]
READABILITY_WORDING: dict[str, str] = _SETTINGS["readability_wording"]
READABILITY_ANSWERS: int = _SETTINGS["readability_answers"]

ROUNDS: int = _SETTINGS["rounds"]
PAIRS_PER_ROUND: int = _SETTINGS["pairs_per_round"]
# An arm's number is how many of a round's training pairs are written ones.
ARMS: dict[str, int] = _SETTINGS["arms"]

# The baseline job tests the starting model, and every other job runs one arm for all its rounds.
BASELINE_JOB = "baseline"
JOBS: tuple[str, ...] = (BASELINE_JOB, *ARMS)


# Return the git commit, and whether the code, settings or data here have uncommitted changes.
# Each job saves it in run_info.json and prints it at every start, so its files trace back to exact code.
def code_version() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=file_paths.ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "configs", "data"],
                             cwd=file_paths.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": commit, "uncommitted_changes": bool(changes)}
