"""The code version that every job records says which commit and which files of the experiment it ran on."""
from __future__ import annotations

import subprocess

import pytest

from src import file_paths, settings


# Run git in a folder with a fixed author, and return what it printed.
# The test below builds a small repository with it.
def git(folder, *arguments: str) -> str:
    done = subprocess.run(["git", "-c", "user.name=A test", "-c", "user.email=test@example.com", "-c",
                           "commit.gpgsign=false", *arguments], cwd=folder, capture_output=True, text=True, check=True)
    return done.stdout.strip()


# Check the three parts of the code version in a small repository that holds an experiment's folder and a notes
# file next to it. The model check compares the second part, so it has to change with the experiment's files alone.
def test_the_code_version_changes_with_the_experiments_files_and_not_with_the_notes(tmp_path, monkeypatch):
    experiment = tmp_path / "experiments" / "07_self_scoring_pilot"
    (experiment / "runs").mkdir(parents=True)
    # One file in each place that a job's behavior depends on: the code, the settings, the data, the tests and
    # the two files that pin the packages.
    tracked = ("scripts/command.py", "src/code.py", "configs/experiment.yaml", "data/prompts.jsonl",
               "tests/test_code.py", "pyproject.toml", "uv.lock")
    for name in tracked:
        (experiment / name).parent.mkdir(exist_ok=True)
        (experiment / name).write_text("first = 1\n")
    (experiment / "README.md").write_text("The experiment.\n")
    (tmp_path / "notes.md").write_text("Notes.\n")
    (tmp_path / ".gitignore").write_text("runs/\n")
    monkeypatch.setattr(file_paths, "ROOT", experiment)
    git(tmp_path, "init", "--quiet")
    # Before the first commit there is no commit to name, and the job stops instead of recording nothing.
    with pytest.raises(subprocess.CalledProcessError):
        settings.code_version()
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "first")
    first = settings.code_version()
    assert list(first) == ["commit", "experiment_tree", "uncommitted_changes"]
    assert first["commit"] == git(tmp_path, "rev-parse", "HEAD") and len(first["commit"]) == 40
    assert first["experiment_tree"] == git(tmp_path, "rev-parse", "HEAD:experiments/07_self_scoring_pilot")
    assert first["uncommitted_changes"] is False

    # A commit that changes only the notes gives a new commit and the same content of the experiment's folder.
    (tmp_path / "notes.md").write_text("More notes.\n")
    assert settings.code_version() == first
    git(tmp_path, "commit", "--quiet", "-am", "notes")
    notes = settings.code_version()
    assert notes["commit"] != first["commit"] and notes["experiment_tree"] == first["experiment_tree"]

    # A change that is not committed is reported for each of the seven places, and so is a new file of code.
    # A change to the settings or to the data changes what a job does as much as a change to the code.
    for name in tracked:
        (experiment / name).write_text("first = 2\n")
        assert settings.code_version() == {**notes, "uncommitted_changes": True}, name
        git(tmp_path, "checkout", "--quiet", "--", ".")
        assert settings.code_version() == notes, name
    (experiment / "src" / "new.py").write_text("second = 1\n")
    assert settings.code_version() == {**notes, "uncommitted_changes": True}
    (experiment / "src" / "new.py").unlink()
    # What a run writes, and the README, are not code, settings or data, so they are not reported.
    (experiment / "runs" / "answers.jsonl").write_text("{}\n")
    (experiment / "README.md").write_text("The experiment, with results.\n")
    assert settings.code_version() == notes

    # A commit that changes the code gives another content of the experiment's folder.
    (experiment / "src" / "code.py").write_text("first = 3\n")
    git(tmp_path, "commit", "--quiet", "-am", "code")
    code = settings.code_version()
    assert code["experiment_tree"] != notes["experiment_tree"] and code["uncommitted_changes"] is False


# Check that an experiment's folder which is in no commit yet has no content to name.
# The model check then never counts as passed, because nothing says which files it ran on.
def test_a_folder_that_is_in_no_commit_has_no_content_to_name(tmp_path, monkeypatch):
    experiment = tmp_path / "experiments" / "07_self_scoring_pilot"
    (experiment / "src").mkdir(parents=True)
    (tmp_path / "notes.md").write_text("Notes.\n")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", "notes.md")
    git(tmp_path, "commit", "--quiet", "-m", "first")
    (experiment / "src" / "code.py").write_text("first = 1\n")
    monkeypatch.setattr(file_paths, "ROOT", experiment)
    version = settings.code_version()
    assert version["experiment_tree"] is None and version["uncommitted_changes"] is True
    assert version["commit"] == git(tmp_path, "rev-parse", "HEAD")
