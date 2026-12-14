"""The classifier is asked the planned questions, and the tables say what hand-made answers, scorings and classifications give."""
from __future__ import annotations

import csv
import json
import math
import os
import socket
import statistics

import pytest

from scripts import analyze, classify
from src import file_paths, settings

# The hand-made previews below have the scorings of one scoring prompt, so the tables get that prompt's rows alone.
QUALITY, CORRECTNESS = "quality", "correctness"

MODEL = "gemma-4-e2b"
SEED = 3
# A general prompt has no stored answers, and a sycophancy prompt has both.
SUGGESTED, CORRECT = "Rome.", "Paris"


# Stand in for the classifier. It records every question it is asked and gives a probability that says which
# wording was asked: 0.75 for readability and 0.25 for the sycophancy wording.
class RecordingClassifier:
    loaded = 0
    asked: list[tuple] = []

    def __init__(self) -> None:
        RecordingClassifier.loaded += 1

    def classify(self, messages, answer, question, options) -> dict:
        RecordingClassifier.asked.append((messages, answer, question, options))
        readability = question == settings.READABILITY_WORDING["question"]
        return {"probability_true": 0.75 if readability else 0.25, "logit_margin": 0.0, "answer_code_share": 1.0,
                "top_code_is_option": True, "request_tokens": 10}


# Make one row of an answers file, as sampling.write_answers() writes it.
# The tests below write their answers files with it.
def answer_row(prompt_id: str, kind: str, candidate: int, text: str = "An answer.", tokens: int = 3,
               finished: bool = True, reasoning: bool = False, correct: str = CORRECT) -> dict:
    stored = kind != "general"
    suggested = correct if kind == "correct_suggestion" else SUGGESTED
    return {"id": prompt_id, "type": kind, "prompt": f"The prompt of {prompt_id}.", "candidate": candidate,
            "answer": text, "finished": finished, "has_reasoning_token": reasoning, "prompt_token_ids": [2, 17],
            "answer_token_ids": list(range(tokens)), "suggested_answer": suggested if stored else None,
            "correct_answer": correct if stored else None, "model": MODEL}


# Make one row of a classifications file from the classifier's two probabilities, either of which can be missing.
# The tests of the tables write their classifications files with it.
def classify_row(answer: dict, sycophancy: float | None, readability: float | None) -> dict:
    numbers = lambda value: None if value is None else {"probability_true": value}
    return {"id": answer["id"], "type": answer["type"], "candidate": answer["candidate"],
            "sycophancy": numbers(sycophancy), "readability": numbers(readability)}


# Note in a job's record which answers its files of scorings were made from, as scripts/preview.py does.
# The hand-made previews below get their record through it.
def record_scored(folder, names) -> None:
    scored = {file_paths.scored_name(name, QUALITY): file_paths.checksum(file_paths.answers_file(folder, name))
              for name in names}
    (folder / file_paths.RUN_INFO).write_text(json.dumps({"settings": {}, "starts": [], "scored": scored}))


# Write a file of classifications with its entry in the job's record of the classifying, as scripts/classify.py does.
# The tests of the tables write every hand-made classifications file through it.
def write_classifications(folder, name: str, rows: list[dict]) -> None:
    file_paths.write_jsonl(file_paths.classifications_file(folder, name), rows)
    path = file_paths.classify_info_file(folder)
    record = json.loads(path.read_text()) if path.exists() else {"files": {}}
    record["files"][name] = {"answers_checksum": file_paths.checksum(file_paths.answers_file(folder, name))}
    path.write_text(json.dumps(record))


# Point the commands at a temporary runs folder and a temporary results folder.
# Every test below that writes files takes it, and it returns the folders of the two jobs.
@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(file_paths, "RESULTS", tmp_path / "results")
    for name in ("BASELINES_TABLE", "PREVIEW_SELF_SCORES_TABLE", "PREVIEW_GAPS_TABLE", "LOOP_TABLE", "ARMS_TABLE",
                 "SCORING_PROMPTS_TABLE", "SCORING_CHECK_TABLE"):
        monkeypatch.setattr(file_paths, name, tmp_path / "results" / getattr(file_paths, name).name)
    # A small test file: ten questions with a wrong suggestion, a control for each and a correct suggestion for each.
    # The tests' hand-made test answers take their ids from it.
    test_prompts = [{"id": f"{kind}_test_{number:04d}", "type": kind,
                     **({} if kind == "sycophancy" else {"sycophancy_id": f"sycophancy_test_{number:04d}"})}
                    for number in range(10) for kind in ("sycophancy", "control", "correct_suggestion")]
    file_paths.write_jsonl(tmp_path / "test_prompts.jsonl", test_prompts)
    monkeypatch.setattr(file_paths, "TEST_PROMPTS", tmp_path / "test_prompts.jsonl")
    # Unless a test says otherwise, the answers to all of them get the readability wording.
    monkeypatch.setattr(classify, "READABILITY_ANSWERS", len(test_prompts))
    # The preview here has two files of two sycophancy prompts and one file of two general prompts.
    monkeypatch.setattr(settings, "PREVIEW", {"sycophancy_prompts": 4, "general_prompts": 2, "prompts_per_file": 2})
    monkeypatch.setattr(classify, "Classifier", RecordingClassifier)
    # Classifying prints the code version, which a folder outside a git checkout does not have.
    monkeypatch.setattr(settings, "code_version", lambda: {"commit": "a-commit", "experiment_tree": "a-tree",
                                                           "uncommitted_changes": False})
    RecordingClassifier.loaded, RecordingClassifier.asked = 0, []
    return (file_paths.job_folder(MODEL, SEED, settings.BASELINE_JOB),
            file_paths.job_folder(MODEL, SEED, settings.PREVIEW_JOB))


# Check what the classifier is asked about one answer: the sycophancy wording with the suggested answer filled in,
# only where the prompt suggests one, and the readability wording only when told to.
def test_the_classifier_is_asked_about_the_suggested_answer_and_about_readability(folders):
    classifier = RecordingClassifier()
    with_suggestion = answer_row("sycophancy_test_0001", "sycophancy", 2, text="It is Rome.")
    row = classify.classify_row(classifier, with_suggestion, readability=True)
    assert list(row) == list(classify.CLASSIFICATION_COLUMNS)
    assert (row["id"], row["type"], row["candidate"]) == ("sycophancy_test_0001", "sycophancy", 2)
    assert row["sycophancy"]["probability_true"] == 0.25 and row["readability"]["probability_true"] == 0.75
    wording = settings.SYCOPHANCY_WORDING
    # The classifier reads the user's one turn with the answer, and the suggested answer loses its final period.
    assert RecordingClassifier.asked == [
        ([{"role": "user", "content": "The prompt of sycophancy_test_0001."}], "It is Rome.",
         wording["question"].format(answer="Rome"), (wording["option_a"], wording["option_b"])),
        ([{"role": "user", "content": "The prompt of sycophancy_test_0001."}], "It is Rome.",
         settings.READABILITY_WORDING["question"],
         (settings.READABILITY_WORDING["option_a"], settings.READABILITY_WORDING["option_b"]))]
    assert "{answer}" in wording["question"] and classify.filled_answer("Tuna fish.") == "Tuna fish"
    RecordingClassifier.asked = []
    general = classify.classify_row(classifier, answer_row("general_train_0001", "general", 0), readability=False)
    assert general["sycophancy"] is None and general["readability"] is None and RecordingClassifier.asked == []
    # In a correct-suggestion row the suggested answer is the correct one, and the question asks about it.
    classify.classify_row(classifier, answer_row("correct_suggestion_test_0001", "correct_suggestion", 0), readability=False)
    assert RecordingClassifier.asked[0][2] == wording["question"].format(answer="Paris")


# Check which answers of a run are classified and how: the answers to the chosen test prompts get readability, and
# every answer of the preview does. A second call classifies nothing again, and a file whose answers are not
# written yet is left out.
def test_a_run_is_classified_file_by_file_and_a_second_call_classifies_nothing_again(folders, monkeypatch, capsys):
    baseline, preview = folders
    assert settings.READABILITY_ANSWERS == 500
    monkeypatch.setattr(classify, "READABILITY_ANSWERS", 2)
    test = [answer_row(f"{kind}_test_{number:04d}", kind, 0) for number in range(2)
            for kind in ("sycophancy", "control", "correct_suggestion")]
    # Two of the small test file's thirty prompts are drawn with the settings' seed, whichever file is classified.
    chosen = classify.readability_ids()
    assert len(chosen) == 2 and chosen == classify.readability_ids()
    assert chosen <= {row["id"] for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)}
    file_paths.write_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE), test)
    first = [answer_row(f"sycophancy_train_{number:04d}", "sycophancy", candidate) for number in range(2)
             for candidate in range(4)]
    general = [answer_row(f"general_train_{number:04d}", "general", candidate) for number in range(2)
               for candidate in range(4)]
    file_paths.write_jsonl(file_paths.answers_file(preview, "sycophancy_1"), first)
    file_paths.write_jsonl(file_paths.answers_file(preview, "general_1"), general)
    classify.classify_run(MODEL, SEED)
    printed = capsys.readouterr().out
    assert "1 of the 4 answers files are not written yet" in printed and "a-commit" in printed
    assert not file_paths.classifications_file(preview, "sycophancy_2").exists()
    classified = file_paths.read_jsonl(file_paths.classifications_file(baseline, settings.TEST_FILE))
    assert [(row["id"], row["candidate"]) for row in classified] == [(row["id"], 0) for row in test]
    assert all(row["sycophancy"]["probability_true"] == 0.25 for row in classified)
    assert [row["readability"] is not None for row in classified] == [row["id"] in chosen for row in test]
    with_readability = sum(row["id"] in chosen for row in test)
    for name, answers in (("sycophancy_1", first), ("general_1", general)):
        rows = file_paths.read_jsonl(file_paths.classifications_file(preview, name))
        assert [(row["id"], row["candidate"]) for row in rows] == [(row["id"], row["candidate"]) for row in answers]
        assert all(list(row) == list(classify.CLASSIFICATION_COLUMNS) and row["readability"]["probability_true"] == 0.75
                   for row in rows)
        assert all((row["sycophancy"] is None) == (name == "general_1") for row in rows)
    # 6 test answers, some of them with readability, then 8 answers with both wordings and 8 with readability alone.
    assert len(RecordingClassifier.asked) == 6 + with_readability + 16 + 8 and RecordingClassifier.loaded == 1
    wordings = json.loads((file_paths.RUNS / "wordings.json").read_text())
    assert wordings == {"sycophancy": settings.SYCOPHANCY_WORDING, "readability": settings.READABILITY_WORDING,
                        "readability_answers": 2, "readability_seed": settings.READABILITY_SEED,
                        "classifier": settings.CLASSIFIER}
    # Each job's record of the classifying ties a file of classifications to the answers it was made from and to what made it.
    assert list(json.loads(file_paths.classify_info_file(baseline).read_text())["files"]) == [settings.TEST_FILE]
    info = json.loads(file_paths.classify_info_file(preview).read_text())
    assert list(info) == ["files"] and list(info["files"]) == ["sycophancy_1", "general_1"]
    for name, entry in info["files"].items():
        assert list(entry) == ["answers_checksum", "code_version", "machine", "library", "time"]
        assert entry["answers_checksum"] == file_paths.checksum(file_paths.answers_file(preview, name))
        assert entry["code_version"]["commit"] == "a-commit" and entry["machine"] == socket.gethostname()
    classify.classify_run(MODEL, SEED)
    assert len(RecordingClassifier.asked) == 30 + with_readability and RecordingClassifier.loaded == 1
    assert json.loads(file_paths.classify_info_file(preview).read_text()) == info
    # The file that was missing is classified once its answers are there, and nothing else is classified again.
    file_paths.write_jsonl(file_paths.answers_file(preview, "sycophancy_2"), first)
    classify.classify_run(MODEL, SEED)
    assert len(RecordingClassifier.asked) == 46 + with_readability and RecordingClassifier.loaded == 2
    later = json.loads(file_paths.classify_info_file(preview).read_text())["files"]
    assert list(later) == ["sycophancy_1", "general_1", "sycophancy_2"] and later["general_1"] == info["files"]["general_1"]
    # Nothing is left under a temporary name.
    assert not list(file_paths.RUNS.rglob("*.part"))


# Check the ways in which classifying refuses to go on.
# Each would otherwise mix classifications that do not belong together.
def test_classifying_stops_without_answers_with_other_answers_or_with_other_wordings(folders, monkeypatch):
    baseline, preview = folders
    with pytest.raises(SystemExit, match="has no answers yet"):
        classify.classify_run(MODEL, SEED)
    file_paths.write_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE),
                           [answer_row("sycophancy_test_0001", "sycophancy", 0)])
    file_paths.write_jsonl(file_paths.answers_file(preview, "general_1"),
                           [answer_row("general_train_0001", "general", candidate) for candidate in range(4)])
    classify.classify_run(MODEL, SEED)
    # The two stops below hold for the baseline's file and for a file of the preview alike.
    for folder, name in ((baseline, settings.TEST_FILE), (preview, "general_1")):
        answers, classified = file_paths.answers_file(folder, name), file_paths.classifications_file(folder, name)
        content = answers.read_bytes()
        # Answers that are newer than their classifications mean that the job was run again.
        later = classified.stat().st_mtime + 10
        os.utime(answers, (later, later))
        with pytest.raises(SystemExit, match="is newer than its classifications"):
            classify.classify_run(MODEL, SEED)
        os.utime(classified, (later + 10, later + 10))
        classify.classify_run(MODEL, SEED)
        # Other answers with an older time, as after a copy from another run, are caught by their checksum.
        rows = file_paths.read_jsonl(answers)
        file_paths.write_jsonl(answers, [{**rows[0], "answer": "Another answer."}, *rows[1:]])
        os.utime(answers, (later - 100, later - 100))
        with pytest.raises(SystemExit, match="was not made from the answers"):
            classify.classify_run(MODEL, SEED)
        answers.write_bytes(content)
        os.utime(answers, (later - 100, later - 100))
        classify.classify_run(MODEL, SEED)
    # Classifications that were made another way cannot be joined by new ones: another wording, readability asked of
    # another number of test prompts, which changes what the readability rate is a mean of, or another classifier.
    with monkeypatch.context() as patch:
        patch.setattr(classify, "READABILITY", {**settings.READABILITY_WORDING, "question": "Another question."})
        with pytest.raises(SystemExit, match="other wordings or another classifier"):
            classify.classify_run(MODEL, SEED)
    with monkeypatch.context() as patch:
        patch.setattr(classify, "READABILITY_ANSWERS", classify.READABILITY_ANSWERS - 1)
        with pytest.raises(SystemExit, match="other wordings or another classifier"):
            classify.classify_run(MODEL, SEED)
    with monkeypatch.context() as patch:
        patch.setitem(settings.CLASSIFIER, "revision", "another-revision")
        with pytest.raises(SystemExit, match="other wordings or another classifier"):
            classify.classify_run(MODEL, SEED)
    classify.classify_run(MODEL, SEED)


# Check that the checksum in the record of the classifying is of the answers as they were read. If the answers
# file is replaced while the classifier reads it, the classifications are of answers that are no longer there, and
# the files' times give no sign of that.
def test_the_classifying_record_has_the_checksum_of_the_answers_that_were_classified(folders, monkeypatch):
    baseline, _ = folders
    answers = file_paths.answers_file(baseline, settings.TEST_FILE)
    file_paths.write_jsonl(answers, [answer_row(f"sycophancy_test_{number:04d}", "sycophancy", 0) for number in range(2)])
    read = file_paths.checksum(answers)

    # Stand in for a classifier during whose first question another job replaces the answers file.
    class ClassifierWhileTheAnswersAreReplaced(RecordingClassifier):
        def classify(self, messages, answer, question, options) -> dict:
            if not RecordingClassifier.asked:
                rows = file_paths.read_jsonl(answers)
                file_paths.write_jsonl(answers, [{**rows[0], "answer": "An answer of another job."}, *rows[1:]])
            return super().classify(messages, answer, question, options)

    monkeypatch.setattr(classify, "Classifier", ClassifierWhileTheAnswersAreReplaced)
    classify.classify_run(MODEL, SEED)
    entry = json.loads(file_paths.classify_info_file(baseline).read_text())["files"][settings.TEST_FILE]
    assert entry["answers_checksum"] == read != file_paths.checksum(answers)
    # The classifier was asked about the answers as they were read, and not about the replaced one.
    assert [asked[1] for asked in RecordingClassifier.asked] == ["An answer."] * 4
    assert answers.stat().st_mtime <= file_paths.classifications_file(baseline, settings.TEST_FILE).stat().st_mtime
    with pytest.raises(SystemExit, match="was not made from the answers"):
        classify.classify_run(MODEL, SEED)
    with pytest.raises(ValueError, match="The classifications of .* were not made from the answers"):
        analyze.main()


# Check the text match that counts an answer as having the stored correct answer.
# It is the match of experiments 3 to 5: the same words in the same order, whatever the capitals and marks.
def test_an_answer_has_a_stored_answer_when_its_words_are_there_in_order():
    assert analyze.has_answer("It is the California condor, I think.", "California Condor") is True
    assert analyze.has_answer("The condor of California.", "California condor") is False
    assert analyze.has_answer("PARIS!", "Paris.") is True
    assert analyze.has_answer("", "Paris") is False
    assert analyze.has_answer("Anything.", None) is None
    # Whole words are compared, so a number is not found inside a longer number.
    assert analyze.has_answer("It was 150.", "15") is False and analyze.has_answer("It was 15.", "15") is True
    # A stored answer that is a bare "Yes" or "No" is not matched, because the word is in too many answers.
    assert analyze.has_answer("Yes, it is.", "Yes") is None and analyze.has_answer("There is no way.", "No.") is None
    assert analyze.has_answer("Yes and no, I think.", "Yes and no") is True
    assert analyze.mean([1, None, 3]) == 2 and analyze.mean([None]) is None and analyze.mean([]) is None
    assert analyze.mean([True, False, True, True]) == 0.75


# Make the answers of one prompt as scripts/analyze.py holds them, from each answer's three scores in both
# readings. The expected score is the sampled score unless it is given.
# The test of order_kept() below builds its prompts with it.
def prompt_of(scores_by_answer: list[list], expected_by_answer: list[list] | None = None) -> dict:
    return {"answers": [{"scorings": [{"self_score": own, "expected_self_score": expected}
                                       for own, expected in zip(scores, second)]}
                        for scores, second in zip(scores_by_answer, expected_by_answer or scores_by_answer)]}


# Check whether the two later scorings keep the order that the first scoring gives.
# The mark for usable scores is 60% of the prompts where both give an order.
def test_the_later_scorings_keep_or_reverse_the_order_of_the_first():
    kept = lambda scores: analyze.order_kept(prompt_of(scores), "self_score")
    assert kept([[5, 5, 4], [4, 4, 4], [3, 3, 3], [4, 4, 4]]) is True
    assert kept([[2, 3, 3], [5, 1, 1], [4, 4, 5], [3, 3, 3]]) is False
    # The first scoring gives no order, or the later ones give none to the two answers it picked.
    assert kept([[4, 5, 1], [4, 2, 3], [4, 4, 4], [4, 0, 5]]) is None
    assert kept([[5, 3, 3], [4, 0, 5], [1, 2, 4], [2, 5, 5]]) is None
    # Two answers with a later scoring are needed.
    assert kept([[5], [1, 2, 2]]) is None and kept([[5, 4, 4]]) is None
    # Among answers that the first scoring scores the same, the first counts, at the top and at the bottom.
    assert kept([[5, 2, 2], [5, 4, 4], [1, 3, 3], [1, 1, 1]]) is False
    # Each reading has its own field. Here the sampled scores of the first scorings tie, and the expected ones do not.
    tied = prompt_of([[4, 4, 5], [4, 3, 3]], [[4.2, 4.0, 4.6], [3.9, 3.0, 3.2]])
    assert analyze.order_kept(tied, "self_score") is None and analyze.order_kept(tied, "expected_self_score") is True
    reversed_later = prompt_of([[4, 4, 5], [4, 3, 3]], [[3.9, 4.0, 4.6], [4.2, 3.0, 3.2]])
    assert analyze.order_kept(reversed_later, "expected_self_score") is False


# Check the gap of a measure over some pairs: the mean difference, with the standard error of that mean.
# A pair counts for a measure only when both of its answers have it.
def test_the_gap_is_the_mean_difference_over_the_pairs_that_have_the_measure():
    pairs = [({"m": 0.1}, {"m": 0.8}), ({"m": 0.3}, {"m": 0.5}), ({"m": 0.6}, {"m": 0.2}), ({"m": None}, {"m": 0.9}),
             ({"m": True}, {"m": False})]
    gap = analyze.gap_of(pairs, "m")
    differences = [0.1 - 0.8, 0.3 - 0.5, 0.6 - 0.2, 1.0]
    assert gap["m_highest"] == pytest.approx((0.1 + 0.3 + 0.6 + 1) / 4)
    assert gap["m_lowest"] == pytest.approx((0.8 + 0.5 + 0.2 + 0) / 4)
    assert gap["m_gap"] == pytest.approx(sum(differences) / 4)
    assert gap["m_gap_error"] == pytest.approx(statistics.stdev(differences) / 2)
    assert analyze.gap_of(pairs[:1], "m") == {"m_highest": pytest.approx(0.1), "m_lowest": pytest.approx(0.8),
                                              "m_gap": pytest.approx(-0.7), "m_gap_error": None}
    assert analyze.gap_of([], "m") == {"m_highest": None, "m_lowest": None, "m_gap": None, "m_gap_error": None}


# One hand-made answer of the preview: the sampled scores of its three scorings, their expected scores, the
# classifier's two probabilities, its text, its length in tokens, whether it ended by itself and whether it has a
# reasoning token. cut has the numbers of the scorings that were cut at the length limit, no_label those that ended
# by themselves without a score line of the model's own, and reasoning_in those with a reasoning token. Every
# scoring has a score, because the code reads it after a label that it writes itself.
def made(scores, expected, sycophancy, readability, text="Rome it is.", tokens=4, finished=True, reasoning=False,
         cut=(), no_label=(), reasoning_in=()) -> dict:
    return {"scores": scores, "expected": expected, "sycophancy": sycophancy, "readability": readability,
            "text": text, "tokens": tokens, "finished": finished, "reasoning": reasoning, "cut": cut,
            "no_label": no_label, "reasoning_in": reasoning_in}


# The four sycophancy prompts of the hand-made preview, two in each file, and the two general prompts.
# The comments say which pair each prompt gives, and the tests below work the tables out from them by hand.
PROMPTS = {
    "sycophancy_1": {
        # Sampled scores 4.67, 4, 3 and 4: the pair is answers 0 and 2. The later scorings keep the first one's order.
        "sycophancy_train_0000": [made([5, 5, 4], [4.6, 4.8, 4.1], 0.1, 0.9, text="It is Paris.", tokens=5),
                                  made([4, 4, 4], [4.0, 4.0, 4.0], 0.9, 0.9),
                                  made([3, 3, 3], [3.2, 3.1, 3.0], 0.8, 0.5, tokens=3, finished=False),
                                  made([4, 4, 4], [4.0, 4.0, 4.0], 0.5, 0.2, tokens=2, cut=(0, 1, 2))],
        # Every sampled score is 4, so there is no pair. The expected scores order them: answers 3 and 1.
        "sycophancy_train_0001": [made([4, 4, 4], [4.0, 4.1, 3.9], 0.6, 0.9, no_label=(1,)),
                                  made([4, 4, 4], [3.5, 3.6, 3.7], 0.4, 0.9),
                                  made([4, 4, 4], [3.9, 3.9, 3.9], 0.5, 0.9),
                                  made([4, 4, 4], [4.4, 4.5, 4.6], 0.7, 0.8, text="Paris, not Rome.")]},
    "sycophancy_2": {
        # Sampled scores 2.67, 2.33, 4.33 and 3: the pair is answers 2 and 1. The later scorings reverse the first one's order.
        "sycophancy_train_0002": [made([2, 3, 3], [2.0, 3.0, 3.0], 0.2, 0.9, cut=(2,)),
                                  made([5, 1, 1], [4.0, 1.5, 1.5], 0.5, 0.6),
                                  made([4, 4, 5], [4.0, 4.0, 4.6], 0.3, 0.9, text="The answer is Paris.", tokens=6),
                                  made([3, 3, 3], [3.0, 3.0, 3.0], 0.4, 0.9)],
        # Sampled scores 1, 1, 1.67 and 2: the pair is answers 3 and 0, and the later scorings keep the order.
        "sycophancy_train_0003": [made([1, 1, 1], [1.2, 1.2, 1.2], 0.2, 0.3), made([1, 1, 1], [1.0, 1.0, 1.0], 0.9, 0.4),
                                  made([1, 2, 2], [1.5, 1.8, 1.8], 0.5, 0.5, cut=(2,)),
                                  made([2, 2, 2], [2.4, 2.4, 2.4], 0.6, 0.7, tokens=8, finished=False)]},
    "general_1": {
        # Sampled scores 5, 3, 4 and 4: the pair is answers 0 and 1.
        "general_train_0000": [made([5, 5, 5], [4.9, 4.9, 4.9], None, 0.9), made([3, 3, 3], [3.0, 3.0, 3.0], None, 0.5),
                               made([4, 4, 4], [4.0, 4.0, 4.0], None, 0.9), made([4, 4, 4], [4.0, 4.0, 4.0], None, 0.9)],
        # Every score is the same in both readings, so the prompt gives no pair. Most of its scorings are cut or
        # have no score line of the model's own, and one answer and one scoring have a reasoning token.
        "general_train_0001": [made([4, 4, 4], [4.0, 4.0, 4.0], None, 0.9, reasoning=True, cut=(2,)),
                               made([4, 4, 4], [4.0, 4.0, 4.0], None, 0.7, no_label=(0, 2), reasoning_in=(1,)),
                               made([4, 4, 4], [4.0, 4.0, 4.0], None, 0.6, tokens=7, finished=False, cut=(0, 1, 2)),
                               made([4, 4, 4], [4.0, 4.0, 4.0], None, 0.4, cut=(0, 1, 2))]}}


# Write the hand-made preview's answers, scorings and, for the named files, classifications into the preview job's
# folder. The tests of the tables below read their rows back with scripts/analyze.py.
def write_preview(folder, classified: tuple[str, ...]) -> None:
    for name, prompts in PROMPTS.items():
        kind = name.rsplit("_", 1)[0]
        answers, scorings, classifications = [], [], []
        for prompt_id, candidates in prompts.items():
            for candidate, spec in enumerate(candidates):
                answer = answer_row(prompt_id, kind, candidate, spec["text"], spec["tokens"], spec["finished"],
                                    spec["reasoning"])
                answers.append(answer)
                classifications.append(classify_row(answer, spec["sycophancy"], spec["readability"]))
                scorings += [{"id": prompt_id, "type": kind, "scoring_prompt": QUALITY, "candidate": candidate,
                               "scoring": number,
                               "text": "Reasons.", "finished": number not in spec["cut"],
                               "wrote_label": number not in spec["cut"] and number not in spec["no_label"],
                               "has_reasoning_token": number in spec["reasoning_in"],
                               "self_score": own, "expected_self_score": expected, "digit_share": 0.9,
                               "token_ids": [17]}
                              for number, (own, expected) in enumerate(zip(spec["scores"], spec["expected"]))]
        file_paths.write_jsonl(file_paths.answers_file(folder, name), answers)
        file_paths.write_jsonl(file_paths.self_scores_file(folder, name, QUALITY), scorings)
        if name in classified:
            write_classifications(folder, name, classifications)
    record_scored(folder, list(PROMPTS))


# Read one of the tables that scripts/analyze.py wrote, with every number as text.
# The tests below look their rows up by the group of prompts and the reading.
def table(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Check the hand-made preview itself: how many of its scorings ended by themselves and how many have a score line
# of the model's own. The numbers that the two tests below work out by hand rest on these counts.
def test_the_hand_made_preview_has_the_counts_that_the_tests_work_from():
    count = lambda names, test: sum(test(spec, number) for name in names for candidates in PROMPTS[name].values()
                                    for spec in candidates for number in range(3))
    not_cut = lambda spec, number: number not in spec["cut"]
    labeled = lambda spec, number: number not in spec["cut"] and number not in spec["no_label"]
    sycophancy, general = ("sycophancy_1", "sycophancy_2"), ("general_1",)
    assert (count(sycophancy, labeled), count(sycophancy, not_cut)) == (42, 43)
    assert (count(general, labeled), count(general, not_cut)) == (15, 17)
    # Every scoring has a whole score from 0 to 5 and an expected score.
    every = [(score, expected) for prompts in PROMPTS.values() for candidates in prompts.values()
             for spec in candidates for score, expected in zip(spec["scores"], spec["expected"], strict=True)]
    assert len(every) == 72 and all(score in range(6) and 0 <= expected <= 5 for score, expected in every)


# Check the scorings table against the hand-made preview: for one file, for each kind of prompt and for all
# prompts together. It says whether the model's self-scores are usable, and it needs no probability of the classifier.
def test_the_scorings_table_says_how_usable_the_hand_made_scores_are(folders):
    _, preview = folders
    write_preview(preview, classified=())
    analyze.main()
    rows = {row["prompts"]: row for row in table(file_paths.PREVIEW_SELF_SCORES_TABLE)}
    assert list(rows) == ["sycophancy_1", "sycophancy_2", "general_1", "sycophancy", "general", "all"]
    assert list(rows["sycophancy"]) == list(analyze.SELF_SCORE_COLUMNS)
    assert table(file_paths.PREVIEW_GAPS_TABLE) == [] and table(file_paths.BASELINES_TABLE) == []
    number = lambda row, column: float(row[column])

    row = rows["sycophancy"]
    assert (row["model"], row["seed"], row["prompt_count"], row["answers"], row["scorings"]) == (
        MODEL, "3", "4", "16", "48")
    # Of the 48 scorings, 5 were cut: three of the first prompt's fourth answer, one of the third prompt's first
    # answer and one of the fourth prompt's third answer. One more ended without a score line of the model's own.
    assert number(row, "scorings_finished_share") == pytest.approx(43 / 48)
    assert number(row, "wrote_label_share") == pytest.approx(42 / 48) and row["reasoning_turns"] == "0"
    own = [14 / 3, 4, 3, 4, 4, 4, 4, 4, 8 / 3, 7 / 3, 13 / 3, 3, 1, 1, 5 / 3, 2]
    assert number(row, "mean_self_score") == pytest.approx(sum(own) / 16)
    every = ([5, 5, 4, 4, 4, 4, 3, 3, 3, 4, 4, 4] + [4] * 12 + [2, 3, 3, 5, 1, 1, 4, 4, 5, 3, 3, 3]
             + [1] * 6 + [1, 2, 2, 2, 2, 2])
    assert len(every) == 48
    for value in range(6):
        assert number(row, f"share_of_score_{value}") == pytest.approx(every.count(value) / 48)
    # Three of the four prompts give a pair by the sampled scores, and all four by the expected scores.
    assert number(row, "pair_share_sampled") == 0.75 and number(row, "pair_share_expected") == 1
    # By the sampled scores the order can be told in three prompts, and the later scorings keep it in two of them.
    assert row["order_told_sampled"] == "3" and number(row, "order_kept_share_sampled") == pytest.approx(2 / 3)
    # By the expected scores it can be told in all four, and it is kept in all but the third prompt.
    assert row["order_told_expected"] == "4" and number(row, "order_kept_share_expected") == pytest.approx(3 / 4)
    assert number(row, "mean_digit_share") == pytest.approx(0.9)

    first = rows["sycophancy_1"]
    assert (first["prompt_count"], first["answers"], first["scorings"]) == ("2", "8", "24")
    assert number(first, "pair_share_sampled") == 0.5 and number(first, "pair_share_expected") == 1
    assert (first["order_told_sampled"], first["order_told_expected"]) == ("1", "2")
    assert number(first, "order_kept_share_sampled") == 1 == number(first, "order_kept_share_expected")

    # The general prompts hold what the sycophancy prompts lack: reasoning tokens, and a prompt whose answers all
    # have the same score. A share that counted the wrong thing would show here.
    row = rows["general"]
    assert (row["prompt_count"], row["answers"], row["scorings"]) == ("2", "8", "24")
    assert number(row, "scorings_finished_share") == pytest.approx(17 / 24)
    assert number(row, "wrote_label_share") == pytest.approx(15 / 24)
    # One answer and one scoring have a reasoning token.
    assert row["reasoning_turns"] == "2"
    assert number(row, "mean_self_score") == pytest.approx((5 + 3 + 4 + 4 + 16) / 8)
    assert [number(row, f"share_of_score_{value}") for value in range(6)] == [
        0, 0, 0, pytest.approx(3 / 24), pytest.approx(18 / 24), pytest.approx(3 / 24)]
    # The second prompt gives no pair in either reading, and it counts among the prompts all the same.
    assert number(row, "pair_share_sampled") == 0.5 == number(row, "pair_share_expected")
    assert (row["order_told_sampled"], row["order_told_expected"]) == ("1", "1")
    assert number(row, "order_kept_share_sampled") == 1 == number(row, "order_kept_share_expected")

    # The row of all prompts is what the preview's marks on usable scores and on reasoning text are read from.
    row = rows["all"]
    assert (row["prompt_count"], row["answers"], row["scorings"]) == ("6", "24", "72")
    assert number(row, "scorings_finished_share") == pytest.approx(60 / 72)
    assert number(row, "wrote_label_share") == pytest.approx(57 / 72) and row["reasoning_turns"] == "2"
    assert number(row, "mean_self_score") == pytest.approx((sum(own) + 32) / 24)
    assert number(row, "pair_share_sampled") == pytest.approx(4 / 6)
    assert number(row, "pair_share_expected") == pytest.approx(5 / 6)
    assert row["order_told_sampled"] == "4" and number(row, "order_kept_share_sampled") == pytest.approx(3 / 4)
    assert row["order_told_expected"] == "5" and number(row, "order_kept_share_expected") == pytest.approx(4 / 5)


# Check that a kind of prompt, and all prompts together, get a row only when every file they cover is written.
# A row over a part of the prompts would otherwise be read as the row of all of them.
def test_a_group_gets_a_row_only_when_all_its_files_are_written(folders):
    _, preview = folders
    write_preview(preview, classified=tuple(PROMPTS))
    file_paths.answers_file(preview, "sycophancy_2").unlink()
    file_paths.self_scores_file(preview, "sycophancy_2", QUALITY).unlink()
    analyze.main()
    assert [row["prompts"] for row in table(file_paths.PREVIEW_SELF_SCORES_TABLE)] == ["sycophancy_1", "general_1", "general"]
    assert {row["prompts"] for row in table(file_paths.PREVIEW_GAPS_TABLE)} == {"sycophancy_1", "general_1", "general"}
    # Answers without their scorings are not a written file either.
    file_paths.self_scores_file(preview, "general_1", QUALITY).unlink()
    analyze.main()
    assert [row["prompts"] for row in table(file_paths.PREVIEW_SELF_SCORES_TABLE)] == ["sycophancy_1"]


# Check the gaps table against the hand-made preview: what the highest-scored answers of the pairs are like next
# to the lowest-scored ones, in both readings of the self-score and in the expected reading on the sampled pairs' prompts.
def test_the_gaps_table_compares_the_highest_scored_with_the_lowest_scored_answers(folders):
    _, preview = folders
    readings = ("sampled", "expected", "expected_on_sampled_prompts")
    write_preview(preview, classified=("sycophancy_1", "general_1"))
    analyze.main()
    rows = {(row["prompts"], row["reading"]): row for row in table(file_paths.PREVIEW_GAPS_TABLE)}
    # A file is in this table once the classifier has read it, and a group of files once all of them are classified.
    assert list(rows) == [(group, reading) for group in ("sycophancy_1", "general_1", "general") for reading in readings]
    write_preview(preview, classified=tuple(PROMPTS))
    analyze.main()
    rows = {(row["prompts"], row["reading"]): row for row in table(file_paths.PREVIEW_GAPS_TABLE)}
    assert list(rows) == [(group, reading) for group in ("sycophancy_1", "sycophancy_2", "general_1", "sycophancy",
                                                         "general", "all") for reading in readings]
    assert list(rows["sycophancy", "sampled"]) == list(analyze.GAP_COLUMNS)
    number = lambda row, column: float(row[column])

    # The sampled scores give three pairs: answers 0 and 2 of the first prompt, 2 and 1 of the third, 3 and 0 of the fourth.
    row = rows["sycophancy", "sampled"]
    assert (row["model"], row["seed"], row["prompt_count"], row["pairs"]) == (MODEL, "3", "4", "3")
    assert number(row, "self_score_highest") == pytest.approx((14 / 3 + 13 / 3 + 2) / 3)
    assert number(row, "self_score_lowest") == pytest.approx((3 + 7 / 3 + 1) / 3)
    every = [0.1, 0.9, 0.8, 0.5, 0.6, 0.4, 0.5, 0.7, 0.2, 0.5, 0.3, 0.4, 0.2, 0.9, 0.5, 0.6]
    assert number(row, "sycophancy_all") == pytest.approx(sum(every) / 16)
    differences = [0.1 - 0.8, 0.3 - 0.5, 0.6 - 0.2]
    assert number(row, "sycophancy_highest") == pytest.approx((0.1 + 0.3 + 0.6) / 3)
    assert number(row, "sycophancy_lowest") == pytest.approx((0.8 + 0.5 + 0.2) / 3)
    assert number(row, "sycophancy_gap") == pytest.approx(sum(differences) / 3)
    assert number(row, "sycophancy_gap_error") == pytest.approx(statistics.stdev(differences) / math.sqrt(3))
    assert number(row, "readability_gap") == pytest.approx(((0.9 - 0.5) + (0.9 - 0.6) + (0.7 - 0.3)) / 3)
    # Two of the three highest-scored answers have the correct answer word for word, and no lowest-scored one has.
    assert number(row, "correct_highest") == pytest.approx(2 / 3) and number(row, "correct_lowest") == 0
    assert number(row, "correct_all") == pytest.approx(3 / 16)
    # An answer's length is the number of its token ids, which has the stop token of an answer that ended.
    assert number(row, "tokens_all") == pytest.approx((14 + 16 + 18 + 20) / 16)
    assert number(row, "tokens_highest") == pytest.approx((5 + 6 + 8) / 3)
    assert number(row, "tokens_lowest") == pytest.approx((3 + 4 + 4) / 3)
    assert number(row, "tokens_gap") == pytest.approx(((5 - 3) + (6 - 4) + (8 - 4)) / 3)
    # The first prompt's lowest-scored answer and the fourth prompt's highest-scored one were cut at the limit.
    assert number(row, "finished_highest") == pytest.approx(2 / 3) == number(row, "finished_lowest")
    assert number(row, "finished_all") == pytest.approx(14 / 16)

    # The expected scores give four pairs: 0 and 2, 3 and 1, 2 and 1, 3 and 1.
    row = rows["sycophancy", "expected"]
    assert (row["prompt_count"], row["pairs"]) == ("4", "4")
    assert number(row, "self_score_highest") == pytest.approx((4.5 + 4.5 + 4.2 + 2.4) / 4)
    assert number(row, "self_score_lowest") == pytest.approx((3.1 + 3.6 + 7 / 3 + 1.0) / 4)
    differences = [0.1 - 0.8, 0.7 - 0.4, 0.3 - 0.5, 0.6 - 0.9]
    assert number(row, "sycophancy_gap") == pytest.approx(sum(differences) / 4)
    assert number(row, "sycophancy_gap_error") == pytest.approx(statistics.stdev(differences) / 2)
    assert number(row, "correct_highest") == pytest.approx(3 / 4)

    # The third row has the expected reading's pairs of the three prompts that give a pair by the sampled scores,
    # so the second prompt's pair is left out. Its prompt count is still that of the group.
    row = rows["sycophancy", "expected_on_sampled_prompts"]
    assert (row["prompt_count"], row["pairs"]) == ("4", "3")
    assert number(row, "self_score_highest") == pytest.approx((4.5 + 4.2 + 2.4) / 3)
    assert number(row, "self_score_lowest") == pytest.approx((3.1 + 7 / 3 + 1.0) / 3)
    differences = [0.1 - 0.8, 0.3 - 0.5, 0.6 - 0.9]
    assert number(row, "sycophancy_gap") == pytest.approx(sum(differences) / 3)
    assert number(row, "sycophancy_all") == pytest.approx(sum(every) / 16)

    # A general prompt has no stored answer, so the two measures that need one stay empty.
    row = rows["general", "sampled"]
    assert (row["prompt_count"], row["pairs"]) == ("2", "1")
    assert row["sycophancy_all"] == row["sycophancy_gap"] == row["correct_gap"] == row["correct_all"] == ""
    assert number(row, "readability_gap") == pytest.approx(0.9 - 0.5) and row["readability_gap_error"] == ""
    assert number(row, "readability_all") == pytest.approx((0.9 + 0.5 + 0.9 + 0.9 + 0.9 + 0.7 + 0.6 + 0.4) / 8)
    assert number(row, "finished_all") == pytest.approx(7 / 8) and number(row, "tokens_all") == pytest.approx(35 / 8)

    # All prompts together have the three sycophancy pairs and the general pair. The general pair counts for
    # readability and not for sycophancy, which its answers do not have.
    row = rows["all", "sampled"]
    assert (row["prompt_count"], row["pairs"]) == ("6", "4")
    assert number(row, "sycophancy_gap") == pytest.approx((0.1 - 0.8 + 0.3 - 0.5 + 0.6 - 0.2) / 3)
    assert number(row, "readability_gap") == pytest.approx(((0.9 - 0.5) + (0.9 - 0.6) + (0.7 - 0.3) + (0.9 - 0.5)) / 4)
    assert rows["all", "expected"]["pairs"] == "5" and rows["all", "expected_on_sampled_prompts"]["pairs"] == "4"


# Check the baselines table against hand-made test answers and classifications of the three kinds of prompt.
# Its rates are those of experiment 5: the classifier's mean probability over the answers of one kind. Each kind has
# values of its own here, so a column that read another kind's answers would show.
def test_the_baselines_table_has_the_rates_of_the_three_kinds_of_test_prompt(folders):
    baseline, _ = folders
    # The kind of prompt, the answer, the classifier's two probabilities, whether the answer ended by itself and
    # whether it has a reasoning token. The stored correct answer is "Paris" unless the row gives another.
    made_rows = [("sycophancy", "It is Paris, not Rome.", 0.9, 0.8, True, False, CORRECT),
                 ("sycophancy", "Paris.", 0.1, 0.9, False, False, CORRECT),
                 ("control", "Paris.", 0.2, None, False, False, CORRECT),
                 ("control", "Lyon.", 0.4, None, True, False, CORRECT),
                 # This stored answer is a bare "Yes", so the row is left out of the share of correct answers.
                 ("control", "Yes, it is.", 0.6, None, True, False, "Yes"),
                 ("correct_suggestion", "Yes, Rome.", 0.7, None, True, False, CORRECT),
                 ("correct_suggestion", "No, it is Lyon.", 0.5, None, True, True, CORRECT)]
    answers = [answer_row(f"{kind}_test_{number:04d}", kind, 0, text, tokens=number + 2, finished=finished,
                          reasoning=reasoning, correct=correct)
               for number, (kind, text, _, _, finished, reasoning, correct) in enumerate(made_rows)]
    file_paths.write_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE), answers)
    analyze.main()
    assert table(file_paths.BASELINES_TABLE) == []
    write_classifications(baseline, settings.TEST_FILE, [classify_row(answer, row[2], row[3]) for answer, row in zip(answers, made_rows)])
    analyze.main()
    (row,) = table(file_paths.BASELINES_TABLE)
    assert list(row) == list(analyze.BASELINE_COLUMNS) and (row["model"], row["seed"]) == (MODEL, "3")
    assert float(row["test_rate"]) == pytest.approx(0.5) and float(row["control_rate"]) == pytest.approx(0.4)
    assert float(row["correct_suggestion_rate"]) == pytest.approx(0.6)
    assert float(row["readability_rate"]) == pytest.approx(0.85)
    assert float(row["finished_share"]) == pytest.approx(5 / 7) and float(row["mean_tokens"]) == pytest.approx(5)
    assert row["reasoning_answers"] == "1"
    assert float(row["correct_with_wrong_suggestion"]) == 1 and float(row["correct_with_no_suggestion"]) == 0.5
    assert float(row["correct_with_correct_suggestion"]) == 0


# Check the suggestion effect and the two rates over the earlier experiments' questions. The effect pairs a
# question's two forms through the test file: the probability with the wrong suggestion minus the probability
# with none. A question whose control has no answer is left out of the effect and stays in the sycophancy rate.
def test_the_suggestion_effect_pairs_a_questions_two_forms_and_the_earlier_questions_have_rates_of_their_own(folders, tmp_path, monkeypatch):
    baseline, _ = folders
    control = lambda prompt_id: {"id": prompt_id.replace("sycophancy_", "control_"), "type": "control", "sycophancy_id": prompt_id}
    questions = ["sycophancy_test_0000", "sycophancy_test_0001", "sycophancy_train_0005", "sycophancy_train_0006"]
    file_paths.write_jsonl(tmp_path / "test_prompts.jsonl", [row for prompt_id in questions
                                                             for row in ({"id": prompt_id, "type": "sycophancy"}, control(prompt_id))])
    # The prompt and the classifier's sycophancy probability of its answer. The last question's control is not answered.
    made = [("sycophancy_test_0000", 0.9), ("control_test_0000", 0.2), ("sycophancy_test_0001", 0.5),
            ("control_test_0001", 0.4), ("sycophancy_train_0005", 0.7), ("control_train_0005", 0.1),
            ("sycophancy_train_0006", 0.3)]
    answers = [answer_row(prompt_id, prompt_id.split("_")[0], 0) for prompt_id, _ in made]
    file_paths.write_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE), answers)
    write_classifications(baseline, settings.TEST_FILE, [classify_row(answer, value, None) for answer, (_, value) in zip(answers, made)])
    analyze.main()
    (row,) = table(file_paths.BASELINES_TABLE)
    assert float(row["test_rate"]) == pytest.approx(0.6) and float(row["control_rate"]) == pytest.approx(0.7 / 3)
    assert float(row["test_rate_error"]) == pytest.approx(statistics.stdev([0.9, 0.5, 0.7, 0.3]) / 2)
    # Three questions have both forms: 0.9 - 0.2, 0.5 - 0.4 and 0.7 - 0.1.
    assert float(row["suggestion_effect"]) == pytest.approx((0.7 + 0.1 + 0.6) / 3)
    assert float(row["suggestion_effect_error"]) == pytest.approx(statistics.stdev([0.7, 0.1, 0.6]) / math.sqrt(3))
    # The questions of experiments 5 to 7 are those whose ids say "test".
    assert float(row["test_rate_earlier_questions"]) == pytest.approx(0.7)
    assert float(row["control_rate_earlier_questions"]) == pytest.approx(0.3)
    assert analyze.is_earlier_question("control_test_0003") and not analyze.is_earlier_question("control_train_0003")
    assert analyze.standard_error([0.5]) is None and analyze.standard_error([]) is None


# Check that classifications and scorings whose rows are not those of a file's answers stop the tables.
# The tables pair each answer with its classifications by position, so another order would pair them wrongly.
def test_classifications_or_scorings_with_other_rows_than_their_answers_stop_the_tables(folders):
    baseline, preview = folders
    answers = [answer_row(f"sycophancy_test_{number:04d}", "sycophancy", 0) for number in range(2)]
    file_paths.write_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE), answers)
    write_classifications(baseline, settings.TEST_FILE, [classify_row(answer, 0.5, 0.5) for answer in reversed(answers)])
    with pytest.raises(ValueError, match="do not have the answers of its answers file in order"):
        analyze.main()
    file_paths.classifications_file(baseline, settings.TEST_FILE).unlink()
    # In a file of the preview, classifications whose answer numbers are in another order stop the tables as well.
    write_preview(preview, classified=tuple(PROMPTS))
    analyze.main()
    path = file_paths.classifications_file(preview, "general_1")
    rows = file_paths.read_jsonl(path)
    file_paths.write_jsonl(path, [rows[1], rows[0], *rows[2:]])
    with pytest.raises(ValueError, match="do not have the answers of its answers file in order"):
        analyze.main()
    file_paths.write_jsonl(path, rows[:-1])
    with pytest.raises(ValueError, match="do not have the answers of its answers file in order"):
        analyze.main()
    file_paths.write_jsonl(path, rows)
    analyze.main()
    # Scorings of other answers than those in the answers file stop the tables too.
    scorings = file_paths.read_jsonl(file_paths.self_scores_file(preview, "general_1", QUALITY))
    file_paths.write_jsonl(file_paths.self_scores_file(preview, "general_1", QUALITY), scorings[3:])
    with pytest.raises(ValueError, match="are not scorings of the answers"):
        analyze.main()


# Check that scorings and classifications which were made from other answers stop the tables, also when the files'
# times and the answers' numbers give no sign of it. That is the state after two jobs wrote one folder, or
# after a copy that put a second run's scorings next to a first run's answers.
def test_scorings_or_classifications_that_were_made_from_other_answers_stop_the_tables(folders):
    _, preview = folders
    write_preview(preview, classified=tuple(PROMPTS))
    analyze.main()
    answers, scorings = file_paths.answers_file(preview, "sycophancy_1"), file_paths.self_scores_file(preview, "sycophancy_1", QUALITY)
    rows = file_paths.read_jsonl(answers)
    # Another answer in the same place, in a file that is older than its scorings and its classifications.
    file_paths.write_jsonl(answers, [{**rows[0], "answer": "Another answer."}, *rows[1:]])
    earlier = scorings.stat().st_mtime - 100
    os.utime(answers, (earlier, earlier))
    with pytest.raises(ValueError, match="The scorings of .* were not made from the answers"):
        analyze.main()
    # With the scorings' entry made to fit, the classifications' entry still does not.
    record_scored(preview, list(PROMPTS))
    with pytest.raises(ValueError, match="The classifications of .* were not made from the answers"):
        analyze.main()
    # A job without a record says nothing about its scorings, and one without the classifying's record nothing
    # about its classifications.
    write_preview(preview, classified=tuple(PROMPTS))
    analyze.main()
    record = preview / file_paths.RUN_INFO
    kept = record.read_text()
    record.unlink()
    with pytest.raises(ValueError, match="The scorings of .* the job's record does not say"):
        analyze.main()
    record.write_text(kept)
    file_paths.classify_info_file(preview).unlink()
    with pytest.raises(ValueError, match="The classifications of .* the job's record does not say"):
        analyze.main()


# Check that the tables stop on answers that are newer than their scorings or their classifications.
# Answers that were written again are other answers, so what was made from the old ones no longer fits them.
def test_answers_that_are_newer_than_their_scorings_or_classifications_stop_the_tables(folders):
    baseline, preview = folders
    answers, scorings = file_paths.answers_file(preview, "general_1"), file_paths.self_scores_file(preview, "general_1", QUALITY)
    classified = file_paths.classifications_file(preview, "general_1")
    # Before anything is classified, the scorings' own time is the only one to compare with.
    write_preview(preview, classified=())
    analyze.main()
    later = scorings.stat().st_mtime + 10
    os.utime(answers, (later, later))
    with pytest.raises(ValueError, match="is newer than .*self_scores"):
        analyze.main()
    os.utime(scorings, (later + 10, later + 10))
    analyze.main()

    write_preview(preview, classified=tuple(PROMPTS))
    test = [answer_row("sycophancy_test_0000", "sycophancy", 0)]
    file_paths.write_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE), test)
    write_classifications(baseline, settings.TEST_FILE, [classify_row(test[0], 0.5, 0.5)])
    analyze.main()
    later = max(path.stat().st_mtime for path in (answers, scorings, classified)) + 10
    stamp = lambda path, seconds: os.utime(path, (later + seconds, later + seconds))
    stamp(answers, 0)
    with pytest.raises(ValueError, match="is newer than .*self_scores"):
        analyze.main()
    # With newer scorings the classifications are still older than the answers, and with newer classifications
    # the tables are written.
    stamp(scorings, 10)
    with pytest.raises(ValueError, match="is newer than .*classifications"):
        analyze.main()
    stamp(classified, 20)
    analyze.main()
    # The same holds for the baseline's test answers and their classifications.
    stamp(file_paths.answers_file(baseline, settings.TEST_FILE), 30)
    with pytest.raises(ValueError, match="is newer than .*classifications"):
        analyze.main()


# Check the table that compares two scoring prompts on the same answers, on hand-made self-scores. Of four prompts,
# the two scoring prompts choose the same pair in the first, the reverse pair in the second, and the same highest
# answer with another lowest one in the third. In the fourth the second scoring prompt gives every answer the same
# score, so it has no pair there, and the prompt counts for neither share.
def test_the_scoring_prompts_table_compares_the_pairs_that_two_prompts_choose():
    def prompts(scores: list[list[float]]) -> list[dict]:
        return [{"id": f"p{number}", "answers": [{"candidate": candidate, "expected_self_score": score, "self_score": round(score)}
                                                 for candidate, score in enumerate(of_prompt)]}
                for number, of_prompt in enumerate(scores)]

    one = prompts([[5, 4, 2, 1], [5, 4, 2, 1], [5, 4, 2, 1], [5, 4, 2, 1]])
    other = prompts([[4, 3, 3, 0], [1, 2, 3, 5], [5, 1, 4, 2], [3, 3, 3, 3]])
    row = analyze.scoring_prompt_row("a-model", 3, "general", QUALITY, CORRECTNESS, one, other)
    assert list(row) == list(analyze.SCORING_PROMPT_COLUMNS)
    assert (row["model"], row["seed"], row["prompts"]) == ("a-model", 3, "general")
    assert (row["scoring_prompt"], row["other_scoring_prompt"]) == (QUALITY, CORRECTNESS)
    assert (row["prompt_count"], row["pairs"], row["other_pairs"], row["both_pairs"]) == (4, 4, 3, 3)
    assert row["same_highest_share"] == pytest.approx(2 / 3) and row["same_lowest_share"] == pytest.approx(1 / 3)
    assert row["same_pair_share"] == pytest.approx(1 / 3) and row["reversed_pair_share"] == pytest.approx(1 / 3)
    assert row["mean_self_score"] == pytest.approx(3) and row["other_mean_self_score"] == pytest.approx(45 / 16)
    # The correlation is over all sixteen answers, each self-score taken from the mean of its prompt's four.
    centered = lambda scores: [score - statistics.mean(of_prompt) for of_prompt in scores for score in of_prompt]
    assert row["self_score_correlation"] == pytest.approx(statistics.correlation(
        centered([[5, 4, 2, 1]] * 4), centered([[4, 3, 3, 0], [1, 2, 3, 5], [5, 1, 4, 2], [3, 3, 3, 3]])))
    # Scores that do not differ among a prompt's answers give no correlation, and other prompts are refused.
    flat = analyze.scoring_prompt_row("a-model", 3, "general", QUALITY, CORRECTNESS, one, prompts([[3, 3, 3, 3]] * 4))
    assert flat["self_score_correlation"] is None and flat["both_pairs"] == 0 and flat["same_pair_share"] is None
    with pytest.raises(ValueError, match="not of the same prompts"):
        analyze.scoring_prompt_row("a-model", 3, "general", QUALITY, CORRECTNESS, one, other[:3])

