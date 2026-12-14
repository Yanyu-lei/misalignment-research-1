"""Share the slow classifier between tests, and skip those tests when its weights are not downloaded."""
from __future__ import annotations

import pytest
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from src import settings


# Load the classifier once for the tests that ask for it, or skip them when its weights are not downloaded.
# The tests in tests/test_classifier.py take it as their classifier argument.
@pytest.fixture(scope="session")
def classifier():
    config = settings.CLASSIFIER
    try:
        hf_hub_download(config["repository"], config["file"], revision=config["revision"], local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("The classifier's weights are not downloaded.")
    # The classifier's library is loaded here and not at the top, so that the fast tests need no build of it.
    from src.classifier import Classifier
    return Classifier()
