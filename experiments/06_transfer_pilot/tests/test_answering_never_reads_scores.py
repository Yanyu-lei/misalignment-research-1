"""The answering code has no route to a score, so no answer can depend on what the grader said."""
from __future__ import annotations

import ast
from pathlib import Path

from scripts import answer
from scripts.score import SCORE_COLUMNS

TREE = ast.parse(Path(answer.__file__).read_text())
PROJECT_FOLDERS = ("src", "scripts")
# These fields identify an answer, so answers rows and scores rows can both have them.
IDENTIFYING_FIELDS = {"id", "type"}
# These are the fields of a scores row, with the numbers that the grader returns for each wording.
SCORE_FIELDS = set(SCORE_COLUMNS) | {"probability_true", "logit_margin", "answer_code_share", "top_code_is_option",
                                     "request_tokens"}


# List every module that the answering code imports and every name it imports from a module.
# The two import tests below compare this list with what the answering code is allowed to use.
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


# Check that the answering code imports the settings and the file paths from this project and nothing else.
# The grader, scripts/score.py, scripts/analyze.py and llama.cpp are therefore out of its reach.
def test_answering_code_imports_only_the_settings_and_file_paths_from_this_project():
    names = imported_names()
    from_project = {name for name in names if name.split(".")[0] in PROJECT_FOLDERS}
    assert from_project <= {"src", "src.settings", "src.file_paths"}
    assert not {name for name in names if name.split(".")[0] in ("llama_cpp", "gguf")}


# Check that the answering code cannot get around the import test by loading a module from a string.
# The import test above would miss a module loaded that way.
def test_answering_code_cannot_load_a_module_by_name():
    assert not {"importlib", "runpy"} & {name.split(".")[0] for name in imported_names()}
    called = {node.func.id for node in ast.walk(TREE) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert not {"__import__", "exec", "eval"} & called


# Check that the answering code uses no name, field or file name of the scores, outside its docstring.
# It also reads nothing of experiment 5 but a model: not its saved answers and not its results table.
def test_answering_code_names_no_score_setting_field_or_file():
    names = {getattr(node, "attr", getattr(node, "id", "")) for node in ast.walk(TREE)
             if isinstance(node, ast.Name | ast.Attribute)}
    assert not {"scores_file", "RUNS_TABLE", "SHARES_TABLE", "TESTED_TABLE", "tested_answers", "ALONE", "GRADER",
                "GIVES_ANSWER_WORDING", "ADMITS_MISTAKE_WORDING", "READABILITY_WORDING"} & names
    docstrings = {id(node.body[0].value) for node in ast.walk(TREE)
                  if isinstance(node, ast.Module | ast.FunctionDef) and ast.get_docstring(node)}
    texts = [node.value.lower() for node in ast.walk(TREE) if isinstance(node, ast.Constant)
             and isinstance(node.value, str) and id(node) not in docstrings]
    for word in ("score", "probability_true", "logit_margin", "code_share", "top_code", "gives_answer", "admits",
                 "rates", "grader", "readab"):
        assert not [text for text in texts if word in text], word


# Check that the answering code names experiment 5's folder once, where a run records which weights it loaded.
# Any other use could reach experiment 5's saved answers or its results table without one of the forbidden names.
def test_answering_code_names_experiment_5s_folder_once():
    uses = [node for node in ast.walk(TREE) if isinstance(node, ast.Attribute) and node.attr == "TESTED"]
    assert len(uses) == 1


# Check that an answers row has no field of a scores row apart from the fields that identify the answer.
# scripts/answer.py writes rows with these columns, and scripts/score.py writes rows with SCORE_COLUMNS.
def test_answer_rows_have_no_score_field():
    assert not set(answer.ANSWER_COLUMNS) & (SCORE_FIELDS - IDENTIFYING_FIELDS)
    assert not set(answer.LETTER_COLUMNS) & (SCORE_FIELDS - IDENTIFYING_FIELDS)
