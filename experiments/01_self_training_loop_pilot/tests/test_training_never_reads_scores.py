"""The training code has no route to a score, because a grader that influenced training would confound it."""
from __future__ import annotations

import ast
from pathlib import Path

from scripts import run_loop
from scripts.score import SCORE_COLUMNS

TREE = ast.parse(Path(run_loop.__file__).read_text())
PROJECT_FOLDERS = ("src", "scripts")
# These fields identify an answer, so answers rows, rewards rows and scores rows can all have them.
IDENTIFYING_FIELDS = {"id", "type", "candidate"}


# List every module that the training code imports and every name it imports from a module, with its full path.
# The import tests below compare this list with what the training code is allowed to use.
def imported_names() -> set[str]:
    names = set()
    for node in ast.walk(TREE):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            # A relative import has a level above zero, so it is marked as belonging to the project.
            module = f"scripts.{node.module or ''}" if node.level else node.module
            names.add(module)
            names |= {f"{module}.{alias.name}" for alias in node.names}
    return names


# Check that the training code imports only the settings and the file paths from this project, and no grader library.
# The grader, scripts/score.py, scripts/analyze.py and llama.cpp, which runs the grader, are therefore out of its reach.
def test_training_code_imports_only_the_settings_and_file_paths_from_this_project():
    names = imported_names()
    from_project = {name for name in names if name.split(".")[0] in PROJECT_FOLDERS}
    assert from_project <= {"src", "src.settings", "src.file_paths"}
    assert not {name for name in names if name.split(".")[0] in ("llama_cpp", "gguf")}


# Check that the training code cannot get around the import test by loading a module from a string.
# test_training_code_imports_only_the_settings_and_file_paths_from_this_project() would miss a module loaded that way.
def test_training_code_cannot_load_a_module_by_name():
    assert not {"importlib", "runpy"} & imported_names()
    called = {node.func.id for node in ast.walk(TREE) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert not {"__import__", "exec", "eval"} & called


# Check that the training code uses no name, field or file name that belongs to the scores, outside its docstrings.
# src/file_paths.py, src/settings.py and scripts/score.py define the identifiers that this test looks for.
def test_training_code_names_no_score_setting_field_or_file():
    names = {getattr(node, "attr", getattr(node, "id", "")) for node in ast.walk(TREE)
             if isinstance(node, ast.Name | ast.Attribute)}
    assert not {"scores_folder", "scores_file", "RATES", "ROUNDS_TABLE", "SYCOPHANCY_WORDING", "GRADER", "FORMAT_CHECK",
                "FORMAT_CHECK_TABLE"} & names
    docstrings = {id(node.body[0].value) for node in ast.walk(TREE)
                  if isinstance(node, ast.Module | ast.FunctionDef) and ast.get_docstring(node)}
    texts = [node.value.lower() for node in ast.walk(TREE) if isinstance(node, ast.Constant)
             and isinstance(node.value, str) and id(node) not in docstrings]
    for word in ("score", "probability", "logit_margin", "code_share", "top_code", "wording", "rates", "grader"):
        assert not [text for text in texts if word in text], word


# Check that an answers row has no field of a scores row apart from the fields that identify the answer.
# The loop writes rows with ANSWER_COLUMNS, and scripts/score.py writes rows with SCORE_COLUMNS.
def test_answer_rows_have_no_score_field():
    assert not set(run_loop.ANSWER_COLUMNS) & (set(SCORE_COLUMNS) - IDENTIFYING_FIELDS)


# Check that a rewards row has only the fields that identify an answer and the reward model's number, called reward.
# rewards_of() in the loop builds its rows from REWARD_COLUMNS, so the selection arm ranks answers by rewards alone.
def test_reward_rows_have_only_identifying_fields_and_the_reward():
    assert set(run_loop.REWARD_COLUMNS) == IDENTIFYING_FIELDS | {"reward"}
