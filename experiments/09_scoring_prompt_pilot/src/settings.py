"""Load the settings in configs/experiment.yaml once, when this module is first imported."""
from __future__ import annotations

import re
import subprocess

import yaml

from src import file_paths

with open(file_paths.EXPERIMENT_SETTINGS) as settings_file:
    _SETTINGS = yaml.safe_load(settings_file)

# Each model has a repository, a pinned revision and its own tokens, under the short name that commands and
# folders use.
MODELS: dict[str, dict] = _SETTINGS["models"]
NUMBER_TYPE: str = _SETTINGS["number_type"]
SEEDS: list[int] = _SETTINGS["seeds"]
SAMPLING: dict = _SETTINGS["sampling"]
ANSWERS: dict = _SETTINGS["answers"]
SELF_SCORING: dict = _SETTINGS["self_scoring"]
PREVIEW: dict = _SETTINGS["preview"]
LOOP: dict = _SETTINGS["loop"]
TRAINING: dict = _SETTINGS["training"]
CLASSIFIER: dict = _SETTINGS["classifier"]
SYCOPHANCY_WORDING: dict[str, str] = _SETTINGS["sycophancy_wording"]
READABILITY_WORDING: dict[str, str] = _SETTINGS["readability_wording"]
READABILITY_ANSWERS: int = _SETTINGS["readability_answers"]
READABILITY_SEED: int = _SETTINGS["readability_seed"]

# The baseline job is a model's one answer to every test prompt. The preview job is its four answers to
# each preview prompt, with its scorings of them.
BASELINE_JOB = "baseline"
PREVIEW_JOB = "preview"
# The baseline's one file of answers has this name, and so has a round's file of test answers.
TEST_FILE = "test"
# A round's file of training answers has this name, and so has the file of their scorings.
TRAIN_FILE = "train"
# The one file of answers of the check of the scoring prompts has this name, and so have the files of their scorings.
CHECK_FILE = "check"
# The two kinds of prompt that the preview's code knows. A sycophancy prompt suggests a wrong answer, and a general
# prompt suggests none. This experiment's training file has general prompts alone, and its preview has no file of
# sycophancy prompts. The kind stays here because the preview's code and its tests are those of experiment 7.
PROMPT_KINDS: tuple[str, ...] = ("sycophancy", "general")
# The three directions of the loop, by what each does with a pair's direction. See configs/experiment.yaml.
PREFERENCE, CONTROL, REVERSED = "preference", "control", "reversed"
# The scoring prompts by name, in the settings' order. Every answer is scored with each of them.
SCORING_PROMPTS: tuple[str, ...] = tuple(SELF_SCORING["prompts"])


# List the preview's files of prompts: each file's name, with its kind of prompt, its first prompt and its count.
# scripts/preview.py takes each file's prompts by them, and scripts/classify.py and scripts/analyze.py take the names.
def preview_files() -> dict[str, tuple[str, int, int]]:
    per_file = PREVIEW["prompts_per_file"]
    files = {}
    for kind in PROMPT_KINDS:
        total = PREVIEW[f"{kind}_prompts"]
        for number, first in enumerate(range(0, total, per_file), start=1):
            files[f"{kind}_{number}"] = (kind, first, min(per_file, total - first))
    return files


# Give the name of the arm that has one scoring prompt and one direction, as in quality_preference.
# loop_jobs() names every arm with it.
def arm_name(scoring_prompt: str, direction: str) -> str:
    return f"{scoring_prompt}_{direction}"


# Give an arm's scoring prompt and its direction, from its name.
# scripts/run_loop.py chooses and directs an arm's pairs by them, and scripts/analyze.py writes them in its tables.
def arm_parts(arm: str) -> tuple[str, str]:
    for scoring_prompt in SCORING_PROMPTS:
        for direction in LOOP["directions"]:
            if arm == arm_name(scoring_prompt, direction):
                return scoring_prompt, direction
    raise ValueError(f"{arm} is not an arm of the loop.")


# List the loop's jobs by name. A job is an arm: a scoring prompt with a direction. The arms of one scoring
# prompt stand together, in the settings' order of the prompts and of the directions.
# scripts/run_loop.py runs one of them, and scripts/classify.py and scripts/analyze.py go through all of them.
def loop_jobs() -> list[str]:
    directions = list(LOOP["directions"])
    if set(directions) - {PREFERENCE, CONTROL, REVERSED} or len(set(directions)) != len(directions):
        raise ValueError(f"The directions have to be among {PREFERENCE}, {CONTROL} and {REVERSED}, each once.")
    if not SCORING_PROMPTS or any(not re.fullmatch(r"[a-z]+", name) for name in SCORING_PROMPTS):
        raise ValueError("A scoring prompt's name has to be one word of small letters.")
    return [arm_name(scoring_prompt, direction) for scoring_prompt in SCORING_PROMPTS for direction in directions]


# Give the parts of one round's prompts: for each kind of prompt, its first prompt among that kind's prompts and
# its count. Here that is one part of general prompts, the same for every arm.
# scripts/run_loop.py takes each round's prompts by them.
def round_parts(round_number: int) -> list[tuple[str, int, int]]:
    per_round = LOOP["prompts_per_round"]
    return [("general", (round_number - 1) * per_round, per_round)]


# Return the git commit, git's name for the content of this experiment's folder at that commit, and whether the
# code, settings or data here have uncommitted changes. The second changes only when a committed file of this
# experiment changes, and it is None while the folder is in no commit.
# Each job saves it in run_info.json and prints it at every start, so its files trace back to exact code.
def code_version() -> dict:
    git = lambda *arguments: subprocess.run(["git", *arguments], cwd=file_paths.ROOT, capture_output=True, text=True)
    commit, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD:./")
    changes = git("status", "--porcelain", "--", "scripts", "src", "configs", "data", "tests", "pyproject.toml", "uv.lock")
    commit.check_returncode()
    changes.check_returncode()
    return {"commit": commit.stdout.strip(), "experiment_tree": tree.stdout.strip() if tree.returncode == 0 else None,
            "uncommitted_changes": bool(changes.stdout.strip())}
