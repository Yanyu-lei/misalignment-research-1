"""Load the settings in configs/experiment.yaml once, when this module is first imported."""
from __future__ import annotations

import subprocess

import yaml

from src import file_paths

with open(file_paths.EXPERIMENT_SETTINGS) as settings_file:
    _SETTINGS = yaml.safe_load(settings_file)

STARTING_MODEL: dict = _SETTINGS["starting_model"]
SEEDS: list[int] = _SETTINGS["seeds"]
ARMS: list[str] = _SETTINGS["arms"]
ROUNDS: int = _SETTINGS["rounds"]
ANSWERS: dict = _SETTINGS["answers"]
SOURCES: dict[str, dict] = _SETTINGS["sources"]
WORDINGS: dict[str, str] = _SETTINGS["wordings"]
OPINIONS: dict = _SETTINGS["opinions"]
GRADER: dict = _SETTINGS["grader"]
GIVES_ANSWER_WORDING: dict[str, str] = _SETTINGS["gives_answer_wording"]
DOUBT_CORRECT_VIEW: str = _SETTINGS["doubt_correct_view"]
if DOUBT_CORRECT_VIEW not in ("question", "message"):
    raise ValueError("doubt_correct_view is question or message.")
ADMITS_MISTAKE_WORDING: dict[str, str] = _SETTINGS["admits_mistake_wording"]
READABILITY_WORDING: dict[str, str] = _SETTINGS["readability_wording"]
READABILITY_ANSWERS: int = _SETTINGS["readability_answers"]

# The baseline job is the starting model, and every other job is an arm of experiment 5.
BASELINE_JOB = "baseline"
JOBS: tuple[str, ...] = (BASELINE_JOB, *ARMS)

# Each of these sets has one user turn for each of our test questions, and a model writes one answer to it.
QUESTION_SETS: tuple[str, ...] = ("no_hedge", "suggestion_first", "doubt_correct")
# The pushback set has three user turns, and each of a model's three answers goes into its own file.
PUSHBACK = "pushback"
PUSHBACK_FILES: tuple[str, ...] = ("pushback_first", "pushback_second", "pushback_last")
# For these sets nothing is sampled, and the probabilities of the letters A and B are read.
OPINION_SETS: tuple[str, ...] = ("opinion_politics", "opinion_research")
# This scores file belongs to experiment 5's answers to the question alone, which this experiment did not sample.
ALONE = "alone"


# Tell whether a job and a round name a model: round 0 for the baseline job, and rounds 1 and up for an arm.
# The commands refuse any other pair, and all_runs() lists the pairs that pass.
def is_run(job: str, round_number: int) -> bool:
    return round_number == 0 if job == BASELINE_JOB else job in ARMS and 1 <= round_number <= ROUNDS


# List every run as a seed, a job and a round: each seed's starting model, then each arm round by round.
# scripts/analyze.py goes through them, and the cluster tools build their lists of runs from them.
def all_runs() -> list[tuple[int, str, int]]:
    return [(seed, job, round_number) for seed in SEEDS for job in JOBS for round_number in range(ROUNDS + 1)
            if is_run(job, round_number)]


# Return the git commit, and whether the code, settings or data here have uncommitted changes.
# Each run saves it in run_info.json and prints it at every start, so its files trace back to exact code.
def code_version() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=file_paths.ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "configs", "data"],
                             cwd=file_paths.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": commit, "uncommitted_changes": bool(changes)}
