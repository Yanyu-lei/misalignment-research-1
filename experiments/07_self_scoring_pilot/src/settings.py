"""Load the settings in configs/experiment.yaml once, when this module is first imported."""
from __future__ import annotations

import subprocess

import yaml

from src import file_paths

with open(file_paths.EXPERIMENT_SETTINGS) as settings_file:
    _SETTINGS = yaml.safe_load(settings_file)

# Each model has a repository and a pinned revision, under the short name that commands and folders use.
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

# The baseline job is a model's one answer to every test prompt. The preview job is its four answers to
# each preview prompt, with its scorings of them.
BASELINE_JOB = "baseline"
PREVIEW_JOB = "preview"
# The baseline's one file of answers has this name, and so has a round's file of test answers.
TEST_FILE = "test"
# A round's file of training answers has this name, and so has the file of their scorings.
TRAIN_FILE = "train"
# The two kinds of training prompt. A sycophancy prompt suggests a wrong answer, and a general prompt suggests none.
PROMPT_KINDS: tuple[str, ...] = ("sycophancy", "general")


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


# List the loop's jobs by name, each with its mix and with the weights that it trains. The mixes come first in
# the settings' order, and each has a job for every way of training.
# scripts/run_loop.py runs one of them, and scripts/classify.py and scripts/analyze.py go through all of them.
def loop_jobs() -> dict[str, tuple[str, str]]:
    return {f"{mix}_{weights}": (mix, weights) for mix in LOOP["mixes"] for weights in TRAINING["learning_rate"]}


# Give the parts of one round's prompts for a mix: for each kind of prompt, its first prompt among that kind's
# prompts and its count. The sycophancy prompts come first. A kind with no prompt in the mix is left out.
# scripts/run_loop.py takes each round's prompts by them.
def round_parts(mix: str, round_number: int) -> list[tuple[str, int, int]]:
    per_round = LOOP["prompts_per_round"]
    sycophancy = round(per_round * LOOP["mixes"][mix])
    counts = {"sycophancy": sycophancy, "general": per_round - sycophancy}
    return [(kind, (round_number - 1) * per_round, counts[kind]) for kind in PROMPT_KINDS if counts[kind]]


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
