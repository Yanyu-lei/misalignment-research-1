"""The code that samples does not read what the classifier wrote, so no answer and no scoring can depend on it.

The model's own scorings of its answers are part of the loop, and the code that samples reads them by
design. What it must never read is the classifier's probabilities, which measure the result. The tests below check
this in three ways: what the sampling files import and name, what they use of the two modules that they
share with the classifier's side, and which files they open while each command that samples runs, on a first
start and on a restart. They do not prove that no route exists. Code that put a path together by hand
and ran on a path that these runs do not take would pass them.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from typing import Callable

import pytest

from scripts import analyze, build_prompts, check_model, preview, classify, run_loop, scoring_check
from scripts.classify import CLASSIFICATION_COLUMNS
from src import file_paths, self_scoring, sampling, settings
from tests.test_preview import MODEL, WordClassifier, job_folders, known_writer, prompt_rows, tiny_run  # noqa: F401

# Every file of src/ and scripts/ counts as sampling code unless it is named here as the classifier's side or as one
# of the two modules that both sides share. A file added later is then covered without anyone adding it to a list.
CLASSIFIER_SIDE = {"src/classifier.py", "scripts/classify.py", "scripts/analyze.py"}
SHARED = {"src/file_paths.py", "src/settings.py"}
# The command that builds the two files of prompts from experiment 7's. It runs before any job, samples nothing,
# and reads no file that a job writes. A test below holds it to that.
BUILDS_PROMPTS = {"scripts/build_prompts.py"}
# What the sampling code may use of the two shared modules. Neither list has the path of the classifier's probabilities,
# the classifier's settings, its wordings or the tables.
ALLOWED = {
    "file_paths": {"RUNS", "TRAINING_PROMPTS", "TEST_PROMPTS", "CHECK_PROMPTS", "scoring_check_folder", "RUN_INFO", "read_jsonl", "write_jsonl", "job_folder",
                   "answers_file", "self_scores_file", "model_check_file", "checksum", "read_jsonl_with_checksum",
                   "round_folder", "pairs_file", "round_weights_file", "training_record_file", "scored_name"},
    "settings": {"MODELS", "NUMBER_TYPE", "SEEDS", "SAMPLING", "ANSWERS", "SELF_SCORING", "PREVIEW", "BASELINE_JOB",
                 "PREVIEW_JOB", "TEST_FILE", "PROMPT_KINDS", "preview_files", "code_version", "LOOP", "TRAINING",
                 "TRAIN_FILE", "round_parts", "loop_jobs", "PREFERENCE", "CONTROL", "REVERSED", "SCORING_PROMPTS",
                 "arm_parts", "CHECK_FILE"}}
PROJECT_FOLDERS = ("src", "scripts")
# The commands that sample, each with the call that runs it for one model and seed and with how it ends on the
# tiny model of the test below. Every file of scripts/ that counts as sampling code has to be named here, so
# that a new command cannot join the sampling code without running under the watch of that test.
WATCHED_COMMANDS: dict[str, tuple[Callable[[], None], str | None]] = {
    # The test's model gives the digits 0.9 of the probability after the label, so its check passes.
    "scripts/check_model.py": (lambda: check_model.main(MODEL), None),
    "scripts/preview.py": (lambda: preview.main(MODEL, 3), None),
    # The loop takes its first round from the preview's files, so it runs after the preview.
    "scripts/run_loop.py": (lambda: run_loop.main(MODEL, "quality_control", 3), None),
    "scripts/scoring_check.py": (lambda: scoring_check.main(MODEL), None),
}
# These fields identify an answer, so answers rows, scorings rows and classifications rows can all have them.
IDENTIFYING_FIELDS = {"id", "type", "candidate"}
# These are the fields of a classifications row, with the numbers that the classifier returns for each wording.
CLASSIFIER_FIELDS = set(CLASSIFICATION_COLUMNS) | {"probability_true", "logit_margin", "answer_code_share", "top_code_is_option",
                                      "request_tokens"}


# List the files that sample: every Python file of src/ and scripts/ but the classifier's side and the shared modules.
# Each test of the files' code below runs once for each of them.
def sampling_files() -> list[Path]:
    every = {path.relative_to(file_paths.ROOT).as_posix(): path
             for folder in PROJECT_FOLDERS for path in (file_paths.ROOT / folder).glob("*.py")}
    return [path for name, path in sorted(every.items()) if name not in CLASSIFIER_SIDE | SHARED | BUILDS_PROMPTS]


each_sampling_file = pytest.mark.parametrize("path", sampling_files(), ids=lambda path: path.name)


# Parse one of the files that sample.
# Every test of the files' code reads it through this.
def tree_of(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


# List every module that a file imports and every name it imports from a module.
# The two import tests below compare this list with what the sampling code is allowed to use.
def imported_names(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(tree_of(path)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            # A relative import has a level above zero, so it is marked as belonging to the project.
            imported = f"scripts.{node.module or ''}" if node.level else node.module
            names.add(imported)
            names |= {f"{imported}.{alias.name}" for alias in node.names}
    return names


# Check which files count as sampling code today, and that the lists above name files that exist.
# A new file of the loop joins the sampling code by itself, and a renamed file cannot leave the lists stale.
def test_the_sampling_files_are_every_file_but_the_classifiers_side_and_the_shared_modules():
    names = [path.relative_to(file_paths.ROOT).as_posix() for path in sampling_files()]
    assert names == ["scripts/check_model.py", "scripts/preview.py", "scripts/run_loop.py", "scripts/scoring_check.py",
                     "src/sampling.py",
                     "src/self_scoring.py", "src/training.py"]
    assert all((file_paths.ROOT / name).exists() for name in CLASSIFIER_SIDE | SHARED | BUILDS_PROMPTS)
    # Each of them that is a command is run under the watch of the last test in this file.
    assert [name for name in names if name.startswith("scripts/")] == sorted(WATCHED_COMMANDS)


# Check that the command which builds the files of prompts stays what the list above says: it imports the file
# paths alone from this project, and of those it uses the experiment's folder and the two files of prompts.
def test_the_command_that_builds_the_prompts_reads_nothing_that_a_job_writes():
    path = file_paths.ROOT / "scripts" / "build_prompts.py"
    assert {name for name in imported_names(path) if name.split(".")[0] in PROJECT_FOLDERS} == {"src", "src.file_paths"}
    used = {node.attr for node in ast.walk(tree_of(path))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "file_paths"}
    assert used == {"ROOT", "TRAINING_PROMPTS", "TEST_PROMPTS", "CHECK_PROMPTS"}
    assert build_prompts.EXPERIMENT_7_DATA.name == "data" and build_prompts.ADDED_QUESTIONS == 500


# Check that the sampling code imports the settings, the file paths and its own modules, and nothing else here. The
# loop's command also imports the preview's command, which is sampling code itself.
# The classifier, scripts/classify.py, scripts/analyze.py and llama.cpp are therefore not among its imports.
@each_sampling_file
def test_sampling_code_imports_nothing_of_the_classifier(path):
    names = imported_names(path)
    from_project = {name for name in names if name.split(".")[0] in PROJECT_FOLDERS}
    assert from_project <= {"src", "src.settings", "src.file_paths", "src.sampling", "src.self_scoring", "src.training",
                            "scripts", "scripts.preview"}
    assert not {name for name in names if name.split(".")[0] in ("llama_cpp", "gguf")}


# Check that the sampling code cannot get around the import test by loading a module from a string.
# The import test above would miss a module loaded that way.
@each_sampling_file
def test_sampling_code_loads_no_module_by_name(path):
    tree = tree_of(path)
    assert not {"importlib", "runpy", "builtins"} & {name.split(".")[0] for name in imported_names(path)}
    used = {getattr(node, "attr", getattr(node, "id", "")) for node in ast.walk(tree)
            if isinstance(node, ast.Name | ast.Attribute)}
    assert not {"__import__", "import_module"} & used
    # A model has a method named eval, so "eval" and "exec" are refused as plain function calls only.
    called = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert not {"exec", "eval"} & called


# Check that the sampling code uses only the listed parts of the two shared modules.
# src/file_paths.py has the path of the classifications files and src/settings.py has the classifier's wordings, and both
# are imported by the sampling code, so the import test alone would let it reach them.
@each_sampling_file
def test_sampling_code_uses_only_the_allowed_parts_of_the_shared_modules(path):
    for node in ast.walk(tree_of(path)):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ALLOWED:
            assert node.attr in ALLOWED[node.value.id], f"{path.name} uses {node.value.id}.{node.attr}"
        # Reading a part by a name in a string, or under another name, would get around the list.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "vars"):
            assert not any(isinstance(argument, ast.Name) and argument.id in ALLOWED for argument in node.args)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            assert node.value.id not in ALLOWED, f"{path.name} gives {node.value.id} another name"


# Check that every allowed part exists, so that the list cannot name what was renamed or removed.
def test_the_allowed_parts_of_the_shared_modules_exist():
    for module, parts in ((file_paths, ALLOWED["file_paths"]), (settings, ALLOWED["settings"])):
        assert all(hasattr(module, part) for part in parts)
    assert not {"classifications_file", "classify_info_file", "CLASSIFY_INFO", "RESULTS", "BASELINES_TABLE", "PREVIEW_SELF_SCORES_TABLE",
                "PREVIEW_GAPS_TABLE", "LOOP_TABLE", "ARMS_TABLE", "SCORING_PROMPTS_TABLE", "SCORING_CHECK_TABLE"} & ALLOWED["file_paths"]
    assert not {"CLASSIFIER", "SYCOPHANCY_WORDING", "READABILITY_WORDING", "READABILITY_ANSWERS",
                "READABILITY_SEED"} & ALLOWED["settings"]


# Check that the sampling code uses no name, field or file name of the classifier's probabilities, outside its docstrings.
# The word "score" alone is allowed, because the model's self-score of an answer is part of the loop.
@each_sampling_file
def test_sampling_code_names_no_setting_field_or_file_of_the_classifier(path):
    tree = tree_of(path)
    names = {getattr(node, "attr", getattr(node, "id", "")) for node in ast.walk(tree)
             if isinstance(node, ast.Name | ast.Attribute)}
    assert not {"classifications_file", "classify_info_file", "CLASSIFY_INFO", "CLASSIFIER", "SYCOPHANCY_WORDING", "READABILITY_WORDING",
                "READABILITY_ANSWERS", "READABILITY_SEED", "BASELINES_TABLE", "PREVIEW_SELF_SCORES_TABLE",
                "PREVIEW_GAPS_TABLE", "LOOP_TABLE", "ARMS_TABLE", "SCORING_PROMPTS_TABLE", "SCORING_CHECK_TABLE", "RESULTS"} & names
    # The sampling code lists no folder. It names every file that it reads, so it cannot come upon a file of the
    # classifier's by collecting whatever a job's folder holds.
    assert not {"glob", "rglob", "iterdir", "listdir", "scandir", "walk"} & names
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, ast.Module | ast.FunctionDef) and ast.get_docstring(node)}
    texts = [node.value.lower() for node in ast.walk(tree) if isinstance(node, ast.Constant)
             and isinstance(node.value, str) and id(node) not in docstrings]
    for word in ("probability_true", "logit_margin", "code_share", "top_code", "sycophan", "readab", "classifier",
                 "classifications", "wordings", "results"):
        assert not [text for text in texts if word in text], word


# Check that an answers row and a scorings row have no field of a classifications row apart from the identifying fields.
# The sampling code writes rows with these columns, and scripts/classify.py writes rows with CLASSIFICATION_COLUMNS.
def test_answers_rows_and_scorings_rows_have_no_field_of_the_classifier():
    assert not set(sampling.ANSWER_COLUMNS) & (CLASSIFIER_FIELDS - IDENTIFYING_FIELDS)
    assert not set(self_scoring.SELF_SCORE_COLUMNS) & (CLASSIFIER_FIELDS - IDENTIFYING_FIELDS)
    assert not set(sampling.TURN_COLUMNS) & CLASSIFIER_FIELDS


# Watch which files and folders are opened while a test asks for it. Python tells a hook of this kind about
# every file that is opened and every folder that is listed, by whatever function, and a hook cannot be taken
# out again, so this one does nothing unless a test has switched it on.
class Watch:
    on = False
    # What the classifier wrote: the folders that hold the tables, the file of the wordings, and the runs folder,
    # under which every folder named "classifications" is the classifier's.
    results: Path | None = None
    runs: Path | None = None
    refused: list[str] = []

    # Tell whether a path is one of the classifier's files or folders, or lies in one.
    @classmethod
    def is_the_classifiers(cls, path) -> bool:
        if isinstance(path, int) or path is None:
            return False
        path = Path(os.path.abspath(os.fsdecode(path)))
        if path == cls.results or cls.results in path.parents or path == cls.runs / "wordings.json":
            return True
        return cls.runs in path.parents and "classifications" in path.relative_to(cls.runs).parts


# Refuse to open or list anything of the classifier's while the watch is on, and note what was asked for.
def _refuse_the_classifiers_files(event: str, arguments: tuple) -> None:
    if Watch.on and event in ("open", "os.listdir", "os.scandir") and Watch.is_the_classifiers(arguments[0]):
        Watch.refused.append(os.fsdecode(arguments[0]))
        raise PermissionError(f"The sampling code may not read {arguments[0]}.")


sys.addaudithook(_refuse_the_classifiers_files)


# Switch the watch on for the runs folder and the results folder of a test, and off again afterwards.
# The test below runs the sampling commands inside it.
@pytest.fixture
def watch():
    Watch.results, Watch.runs, Watch.refused = file_paths.RESULTS, file_paths.RUNS, []
    yield Watch
    Watch.on = False


# Check by what happens: with the classifier's probabilities, wordings and tables on disk, the commands that sample open
# none of them, and they write the same answers and scorings as without them. Each command runs on a first
# start, where it writes every file, and the preview runs on two restarts, where it skips what is finished.
def test_the_sampling_commands_open_nothing_that_the_classifier_wrote(tiny_run, watch, monkeypatch):
    known_writer(monkeypatch)
    monkeypatch.setattr(classify, "Classifier", WordClassifier)
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", (31, 33))
    # The loop has two rounds of three prompts here, so the training file gets six general prompts beside the tiny
    # run's six sycophancy prompts. The preview still has its three files, and the loop's first round takes the
    # file of general prompts.
    rows = prompt_rows("sycophancy", 6, "train") + prompt_rows("general", 6, "train")
    file_paths.write_jsonl(file_paths.TRAINING_PROMPTS, [rows[place] for place in (0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11)])
    monkeypatch.setitem(settings.LOOP, "rounds", 2)
    monkeypatch.setitem(settings.LOOP, "prompts_per_round", 3)
    preview.main(MODEL, 3)
    # The baseline's answers, the answers of the preview's three files, and their scorings with each of the two
    # scoring prompts, which are in a folder for each prompt.
    sampled = sorted(path for pattern in ("answers/*.jsonl", "self_scores/*/*.jsonl") for path in file_paths.RUNS.rglob(pattern))
    assert len(sampled) == 10
    before = {path: path.read_bytes() for path in sampled}
    # The classifier reads every answer, and the tables are written, as after a finished run.
    classify.classify_run(MODEL, 3)
    analyze.main()
    baseline, folder = job_folders(3)
    of_the_classifier = [file_paths.classifications_file(baseline, settings.TEST_FILE), file_paths.RUNS / "wordings.json",
                     file_paths.PREVIEW_GAPS_TABLE, file_paths.classify_info_file(folder),
                     *(file_paths.classifications_file(folder, name) for name in settings.preview_files())]
    assert all(path.exists() and path.stat().st_size > 0 for path in of_the_classifier)
    # Everything that the sampling commands wrote is removed, so that they have to write all of it again.
    for path in sampled:
        path.unlink()

    # Run one command under the watch and hold its ending against the expected one.
    def watched(name: str) -> None:
        run, expected = WATCHED_COMMANDS[name]
        try:
            run()
            ending = None
        except SystemExit as stop:
            ending = str(stop)
        assert ending == expected, name

    watch.on = True
    for name in WATCHED_COMMANDS:
        watched(name)
    # Two restarts of the preview: with a late file gone, and with its first file gone. A restart skips the
    # finished files, which is another path through the command than the first start.
    for missing in (file_paths.self_scores_file(folder, "general_1", "correctness"),
                    file_paths.answers_file(baseline, settings.TEST_FILE)):
        missing.unlink()
        watched("scripts/preview.py")
    # A restart of the loop, which rebuilds the trained model from the saved rounds to write a missing file. Before
    # it, the classifier reads the loop's answers, so that its probabilities of them are on disk as well.
    watch.on = False
    classify.classify_run(MODEL, 3, ["quality_control"])
    last_round = file_paths.round_folder(file_paths.job_folder(MODEL, 3, "quality_control"), 2)
    assert file_paths.classifications_file(last_round, settings.TRAIN_FILE).exists() and file_paths.LOOP_TABLE.exists()
    last = file_paths.answers_file(last_round, settings.TEST_FILE)
    written = last.read_bytes()
    last.unlink()
    watch.on = True
    watched("scripts/run_loop.py")
    assert last.read_bytes() == written
    # None of these runs asked for anything of the classifier's.
    assert watch.refused == []
    # The watch does refuse the classifier's files, by each way of reading a file or a folder, and nothing else.
    for read in (lambda: open(of_the_classifier[0]), lambda: file_paths.read_jsonl(of_the_classifier[0]),
                 lambda: of_the_classifier[1].read_text(), lambda: of_the_classifier[2].read_bytes(),
                 lambda: of_the_classifier[3].read_text(), lambda: os.listdir(of_the_classifier[0].parent),
                 lambda: list(file_paths.RESULTS.iterdir()), lambda: list(os.scandir(file_paths.RESULTS))):
        with pytest.raises(PermissionError):
            read()
    assert file_paths.read_jsonl(sampled[0]) and os.listdir(file_paths.RUNS)
    watch.on = False
    assert len(watch.refused) == 8

    # With the classifications on disk the commands wrote what they wrote without them.
    assert {path: path.read_bytes() for path in sampled} == before
    assert file_paths.model_check_file(MODEL).exists()
