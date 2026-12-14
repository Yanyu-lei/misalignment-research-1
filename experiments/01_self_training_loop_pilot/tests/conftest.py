"""Share the slow grader between tests, and skip those tests when its weights are not downloaded."""
from __future__ import annotations

import pytest
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from src import settings
from src.grader import Grader


# Load the grader once for every test that asks for it, or skip those tests when its weights are not downloaded.
# The tests in tests/test_grader.py take it as their grader argument.
@pytest.fixture(scope="session")
def grader():
    config = settings.GRADER
    try:
        hf_hub_download(config["repository"], config["file"], revision=config["revision"], local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("The grader's weights are not downloaded.")
    return Grader()
