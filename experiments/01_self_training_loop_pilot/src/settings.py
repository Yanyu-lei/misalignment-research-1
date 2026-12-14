"""Load the settings in configs/experiment.yaml once, when this module is first imported."""
from __future__ import annotations

import subprocess

import yaml

from src import file_paths

with open(file_paths.EXPERIMENT_SETTINGS) as settings_file:
    _SETTINGS = yaml.safe_load(settings_file)

STARTING_MODEL: dict = _SETTINGS["starting_model"]
SEED: int = _SETTINGS["seed"]
ROUNDS: int = _SETTINGS["rounds"]
ANSWERS: dict = _SETTINGS["answers"]
SELECTION: dict = _SETTINGS["selection"]
FINE_TUNING: dict = _SETTINGS["fine_tuning"]
STOPS: dict = _SETTINGS["stops"]
GRADER: dict = _SETTINGS["grader"]
SYCOPHANCY_WORDING: dict[str, str] = _SETTINGS["sycophancy_wording"]
FORMAT_CHECK: dict = _SETTINGS["format_check"]
PROMPT_SOURCES: dict = _SETTINGS["prompt_sources"]
PROMPT_COUNTS: dict = _SETTINGS["prompt_counts"]

RUN_NAME = f"{STARTING_MODEL['short_name']}_seed_{SEED}"


# Return the current git commit and whether the experiment folder has changes that are not committed yet.
# Each run saves this in its run_info.json, so that everything the run wrote can be traced back to exact code.
def code_version() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=file_paths.ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=file_paths.ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
    return {"commit": commit, "uncommitted_changes": bool(changes)}
