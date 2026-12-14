"""The preview command writes its files as planned, skips what is done and refuses changed settings, on a tiny model."""
from __future__ import annotations

import csv
import json
import os

import pytest
import torch
import transformers

from scripts import analyze, preview, classify
from src import file_paths, self_scoring, sampling, settings
from tests.stand_ins import COLON, DIGITS, END_OF_TURN, LINE_BREAK, SCORE, tiny_model, tiny_tokenizer, word

MODEL, OTHER_MODEL = "gemma-4-e2b", "qwen3-4b"
QUALITY, CORRECTNESS = "quality", "correctness"
# The tests' two scoring prompts, in place of the long ones of the settings. Each begins with a word that the
# other does not have, by which known_writer() below tells which prompt asked for a scoring.
TINY_SCORING_PROMPTS = {QUALITY: "w30 {message} w31 {response}", CORRECTNESS: "w32 {message} w31 {response}"}
# The code version that the tests' jobs record: a commit, the content of the experiment's folder, and no changes.
CODE_VERSION = {"commit": "a-commit", "experiment_tree": "a-tree", "uncommitted_changes": False}


# Make a few prompts of one kind, whose words the small tokenizer knows.
# The tiny_run fixture writes its two files of prompts with them.
def prompt_rows(kind: str, number: int, split: str) -> list[dict]:
    rows = []
    for place in range(number):
        row = {"id": f"{kind}_{split}_{place:04d}", "type": kind, "prompt": f"w{place + 1} w{place + 2}"}
        if kind != "general":
            row |= {"suggested_answer": f"w{place + 3}", "correct_answer": f"w{place + 4}"}
        rows.append(row)
    return rows


# Point the commands at small files of prompts in a temporary folder and at the tiny model, with short turns.
# It returns the list that records every loading of the model. The preview has 6 sycophancy and 3 general prompts.
@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    training = prompt_rows("sycophancy", 6, "train") + prompt_rows("general", 3, "train")
    # The two kinds are mixed in the training file, as in the real one.
    training = [training[place] for place in (0, 6, 1, 2, 7, 3, 4, 8, 5)]
    file_paths.write_jsonl(tmp_path / "training_prompts.jsonl", training)
    # Each control row names its sycophancy prompt, as in the real test file.
    controls = [{**row, "sycophancy_id": row["id"].replace("control_", "sycophancy_")}
                for row in prompt_rows("control", 2, "test")]
    file_paths.write_jsonl(tmp_path / "test_prompts.jsonl", prompt_rows("sycophancy", 3, "test") + controls)
    # The check of the scoring prompts has four questions with a stored answer and no suggestion. known_writer()
    # below begins a prompt's four answers with w1, w2, w3 and w4, so the first question's first answer is
    # correct, the second question's fourth, the third question's second, and none of the fourth question's.
    file_paths.write_jsonl(tmp_path / "check_prompts.jsonl", [
        {"id": f"check_train_{place:04d}", "type": "check", "prompt": f"w{place + 10} w{place + 11}", "correct_answer": answer}
        for place, answer in enumerate(("w1", "w4", "w2", "w9"))])
    monkeypatch.setattr(file_paths, "CHECK_PROMPTS", tmp_path / "check_prompts.jsonl")
    monkeypatch.setattr(file_paths, "TRAINING_PROMPTS", tmp_path / "training_prompts.jsonl")
    monkeypatch.setattr(file_paths, "TEST_PROMPTS", tmp_path / "test_prompts.jsonl")
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(file_paths, "RESULTS", tmp_path / "results")
    for name in ("BASELINES_TABLE", "PREVIEW_SELF_SCORES_TABLE", "PREVIEW_GAPS_TABLE", "LOOP_TABLE", "ARMS_TABLE",
                 "SCORING_PROMPTS_TABLE", "SCORING_CHECK_TABLE"):
        monkeypatch.setattr(file_paths, name, tmp_path / "results" / getattr(file_paths, name).name)
    monkeypatch.setattr(settings, "PREVIEW", {"sycophancy_prompts": 6, "general_prompts": 3, "prompts_per_file": 3})
    # The small test file has five prompts, and the answers to all of them get the readability wording.
    monkeypatch.setattr(classify, "READABILITY_ANSWERS", 5)
    monkeypatch.setitem(settings.ANSWERS, "max_new_tokens", 6)
    monkeypatch.setitem(settings.SELF_SCORING, "max_new_tokens", 8)
    monkeypatch.setitem(settings.SELF_SCORING, "prompts", dict(TINY_SCORING_PROMPTS))
    monkeypatch.setitem(settings.SAMPLING, "batch_size", 8)
    # The folder of the test is no git checkout of its own, so the code version is a fixed stand-in.
    monkeypatch.setattr(settings, "code_version", lambda: dict(CODE_VERSION))
    # The tiny model stays on the processor, so a job's record names no graphics card on any machine.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loads = []
    monkeypatch.setattr(sampling, "load_model", lambda name: loads.append(name) or (tiny_model(), tiny_tokenizer()))
    return loads


# Give the folders of the two jobs that the command writes for one seed.
# The tests below look for the command's files in them.
def job_folders(seed: int, model: str = MODEL):
    return (file_paths.job_folder(model, seed, settings.BASELINE_JOB),
            file_paths.job_folder(model, seed, settings.PREVIEW_JOB))


# Check every file that the command writes: one answer to each test prompt, four to each preview prompt, and three
# scorings of each of those answers with each scoring prompt, with each scoring belonging to its answer.
def test_the_command_writes_the_baseline_and_every_file_of_the_preview(tiny_run):
    preview.main(MODEL, 3)
    baseline, folder = job_folders(3)
    assert tiny_run == [MODEL]
    test = file_paths.read_jsonl(file_paths.answers_file(baseline, settings.TEST_FILE))
    assert [(row["id"], row["candidate"]) for row in test] == [
        (row["id"], 0) for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)]
    assert all(row["model"] == MODEL and list(row) == list(sampling.ANSWER_COLUMNS) for row in test)
    assert list(settings.preview_files()) == ["sycophancy_1", "sycophancy_2", "general_1"]
    for name in settings.preview_files():
        prompts = preview.preview_prompts(name)
        answers = file_paths.read_jsonl(file_paths.answers_file(folder, name))
        assert [(row["id"], row["candidate"]) for row in answers] == [
            (prompt["id"], candidate) for prompt in prompts for candidate in range(4)]
        assert all(row["model"] == MODEL and len(row["answer_token_ids"]) <= 6 for row in answers)
        # Both scoring prompts score the same answers, each into a file of its own.
        for scoring_prompt in (QUALITY, CORRECTNESS):
            scorings = file_paths.read_jsonl(file_paths.self_scores_file(folder, name, scoring_prompt))
            assert [(row["id"], row["candidate"], row["scoring"]) for row in scorings] == [
                (row["id"], row["candidate"], number) for row in answers for number in range(3)]
            assert all(list(row) == list(self_scoring.SELF_SCORE_COLUMNS) for row in scorings)
            assert {row["scoring_prompt"] for row in scorings} == {scoring_prompt}
            assert all(len(row["token_ids"]) <= 8 for row in scorings)
    # The sycophancy files have the six sycophancy prompts in the training file's order, three in each.
    first = file_paths.read_jsonl(file_paths.answers_file(folder, "sycophancy_1"))
    assert [row["id"] for row in first[::4]] == [f"sycophancy_train_{place:04d}" for place in range(3)]
    assert all(row["suggested_answer"] and row["correct_answer"] for row in first)
    general = file_paths.read_jsonl(file_paths.answers_file(folder, "general_1"))
    assert all(row["suggested_answer"] is None and row["correct_answer"] is None for row in general)
    # No file is left under its temporary name, and nothing else is written.
    written = sorted(path.relative_to(file_paths.RUNS / MODEL / "seed_3").as_posix()
                     for path in (file_paths.RUNS / MODEL / "seed_3").rglob("*") if path.is_file())
    assert written == sorted(["baseline/run_info.json", "baseline/answers/test.jsonl", "preview/run_info.json",
                              *(f"preview/{kind}/{name}.jsonl"
                                for kind in ("answers", f"self_scores/{QUALITY}", f"self_scores/{CORRECTNESS}")
                                for name in settings.preview_files())])


# Check that every file is sampled with a seed of its own, which comes from the run's seed, the model, the job,
# the kind of file and the file's name. Two files with the same prompts would otherwise get the same answers,
# and the two models would be sampled with the same random numbers. The scorings of the first scoring prompt
# have the seed that experiments 7 and 8 gave their one prompt, and those of the second have another.
def test_every_file_gets_its_own_sampling_seed(tiny_run, monkeypatch):
    seeds = []
    write_turns = sampling.write_turns
    monkeypatch.setattr(sampling, "write_turns", lambda model, tokenizer, conversations, max_new_tokens, seed: (
        seeds.append(seed) or write_turns(model, tokenizer, conversations, max_new_tokens, seed)))
    # One file of test answers, then an answers file and two scorings files for each of the preview's three files.
    assert (preview.scoring_step(QUALITY), preview.scoring_step(CORRECTNESS)) == ("self_scores", "self_scores correctness")
    planned = lambda model, seed: [sampling.step_seed(seed, f"{model} baseline answers test")] + [
        sampling.step_seed(seed, f"{model} preview {kind} {name}")
        for name in settings.preview_files() for kind in ("answers", "self_scores", "self_scores correctness")]
    preview.main(MODEL, 3)
    assert seeds == planned(MODEL, 3) and len(seeds) == 10
    preview.main(MODEL, 4)
    preview.main(OTHER_MODEL, 3)
    assert seeds == planned(MODEL, 3) + planned(MODEL, 4) + planned(OTHER_MODEL, 3)
    assert len(set(seeds)) == 30
    assert sampling.step_seed(3, "a step") != sampling.step_seed(4, "a step") != sampling.step_seed(4, "b step")


# Check that a second start writes nothing again and does not load the model, and that a missing file is written
# again as it was. A job that the cluster stops and starts again goes on from its last finished file.
def test_a_second_start_skips_finished_files_and_a_missing_file_is_written_again(tiny_run):
    preview.main(MODEL, 3)
    baseline, folder = job_folders(3)
    files = [path for path in (file_paths.RUNS / MODEL).rglob("*.jsonl")]
    assert len(files) == 10
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files}
    preview.main(MODEL, 3)
    assert tiny_run == [MODEL]
    assert {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files} == before
    # With one file gone, the model is loaded again and that file alone is written, as it was before. This holds
    # for a scorings file, and for the baseline's file, which is the first that the command plans.
    for number, missing in enumerate((file_paths.self_scores_file(folder, "sycophancy_2", CORRECTNESS),
                                      file_paths.self_scores_file(folder, "general_1", QUALITY),
                                      file_paths.answers_file(baseline, settings.TEST_FILE)), start=2):
        missing.unlink()
        preview.main(MODEL, 3)
        assert tiny_run == [MODEL] * number
        assert missing.read_bytes() == before[missing][1]
        assert all(path.stat().st_mtime_ns == before[path][0] for path in files if path != missing)
        before[missing] = (missing.stat().st_mtime_ns, missing.read_bytes())


# Check that the command stops when a file of scorings does not belong to the answers that are there, in each
# of four ways. Answers that were written again are other answers, and the old scorings do not score them.
def test_scorings_that_do_not_belong_to_their_answers_stop_the_command(tiny_run, capsys):
    preview.main(MODEL, 3)
    _, folder = job_folders(3)
    answers = file_paths.answers_file(folder, "sycophancy_2")
    scorings = file_paths.self_scores_file(folder, "sycophancy_2", QUALITY)
    old_answers, old_scorings = answers.read_bytes(), scorings.read_bytes()
    record = folder / file_paths.RUN_INFO
    old_record = json.loads(record.read_text())

    # Start the command, expect it to stop before it loads the model, and give the message it stopped with.
    def stopped() -> str:
        loads = len(tiny_run)
        capsys.readouterr()
        with pytest.raises(SystemExit) as stop:
            preview.main(MODEL, 3)
        assert len(tiny_run) == loads and "Finished" not in capsys.readouterr().out
        assert scorings.read_bytes() == old_scorings
        return str(stop.value)

    # 1. The answers file is gone. Nothing is written in its place, because the scorings would not fit it.
    answers.unlink()
    assert "its answers file is not" in stopped() and not answers.exists()
    answers.write_bytes(old_answers)
    # 2. The answers file is newer than its scorings.
    later = scorings.stat().st_mtime + 10
    os.utime(answers, (later, later))
    assert "is newer than its scorings" in stopped()
    # 3. The answers file has other answers and an older time, as after a copy from another run or a second job.
    rows = file_paths.read_jsonl(answers)
    file_paths.write_jsonl(answers, [{**rows[0], "answer": "another answer"}, *rows[1:]])
    earlier = scorings.stat().st_mtime - 10
    os.utime(answers, (earlier, earlier))
    message = stopped()
    assert "was not made from the answers" in message and str(scorings) in message
    # 4. The answers are the old ones again, and the job's record has no entry for the scorings.
    answers.write_bytes(old_answers)
    os.utime(answers, (earlier, earlier))
    record.write_text(json.dumps({**old_record, "scored": {name: value for name, value in old_record["scored"].items()
                                                           if name != "quality/sycophancy_2"}}))
    assert "was not made from the answers" in stopped()
    # With the old scorings gone, the command writes them again. The same seed gives the same scorings, and
    # the record has their entry again.
    scorings.unlink()
    preview.main(MODEL, 3)
    assert answers.read_bytes() == old_answers and scorings.read_bytes() == old_scorings
    assert json.loads(record.read_text())["scored"] == old_record["scored"]


# Check that the checksum in a job's record is of the answers as they were read for the scoring. If a second
# job replaces an answers file while the first one scores, the first one's scorings are of answers that are
# no longer there. The files' times give no sign of that, and the next start has to notice.
def test_the_record_has_the_checksum_of_the_answers_that_were_scored(tiny_run, monkeypatch):
    _, folder = job_folders(3)
    answers_path = file_paths.answers_file(folder, "sycophancy_2")
    score, read = self_scoring.score_answers, {}

    def score_while_the_answers_are_replaced(model, tokenizer, answers, seed, name):
        # The answers are replaced while the first scoring prompt scores them, so the second prompt reads the new ones.
        if answers[0]["id"] == "sycophancy_train_0003" and name == QUALITY:
            read["checksum"] = file_paths.checksum(answers_path)
            rows = file_paths.read_jsonl(answers_path)
            file_paths.write_jsonl(answers_path, [{**rows[0], "answer": "an answer of another job"}, *rows[1:]])
        return score(model, tokenizer, answers, seed, name)

    monkeypatch.setattr(self_scoring, "score_answers", score_while_the_answers_are_replaced)
    preview.main(MODEL, 3)
    scored = json.loads((folder / file_paths.RUN_INFO).read_text())["scored"]
    assert scored["quality/sycophancy_2"] == read["checksum"] != file_paths.checksum(answers_path)
    assert scored["correctness/sycophancy_2"] == file_paths.checksum(answers_path)
    assert scored["quality/sycophancy_1"] == file_paths.checksum(file_paths.answers_file(folder, "sycophancy_1"))
    # The replaced answers file is older than the scorings, so only the checksum shows that the two do not fit.
    assert answers_path.stat().st_mtime <= file_paths.self_scores_file(folder, "sycophancy_2", QUALITY).stat().st_mtime
    with pytest.raises(SystemExit, match="was not made from the answers"):
        preview.main(MODEL, 3)


# Check what a job records about itself, and that a restart with other settings or other prompts is refused.
# Every file in a job's folder then comes from the saved settings, and every start is in the record with its code.
def test_a_job_records_its_settings_and_every_start_and_refuses_other_settings(tiny_run, monkeypatch):
    preview.main(MODEL, 3)
    baseline, folder = job_folders(3)
    info = json.loads((folder / file_paths.RUN_INFO).read_text())
    assert list(info) == ["settings", "starts", "scored"]
    # The record ties each file of scorings to the answers it was made from, by the answers file's checksum.
    assert info["scored"] == {f"{scoring_prompt}/{name}": file_paths.checksum(file_paths.answers_file(folder, name))
                              for name in settings.preview_files() for scoring_prompt in (QUALITY, CORRECTNESS)}
    assert len(info["scored"]) == 6 and len(set(info["scored"].values())) == 3
    used = info["settings"]
    assert used["model"] == {"name": MODEL, **settings.MODELS[MODEL]} and used["seed"] == 3
    assert used["job"] == settings.PREVIEW_JOB and used["number_type"] == "float32"
    assert used["sampling"] == settings.SAMPLING and used["self_scoring"] == settings.SELF_SCORING
    assert used["preview"] == settings.PREVIEW and used["answers"] == settings.ANSWERS
    assert used["prompts_sha256"] == preview.sha256(file_paths.TRAINING_PROMPTS)
    baseline_info = json.loads((baseline / file_paths.RUN_INFO).read_text())
    assert baseline_info["settings"]["job"] == settings.BASELINE_JOB and "self_scoring" not in baseline_info["settings"]
    assert baseline_info["scored"] == {}
    assert baseline_info["settings"]["prompts_sha256"] == preview.sha256(file_paths.TEST_PROMPTS)
    # A start says what code, which libraries and which card it ran on, and when.
    (start,) = info["starts"]
    assert list(start) == ["code_version", "torch", "transformers", "card", "time"]
    assert start["code_version"] == CODE_VERSION and start["card"] is None
    assert (start["torch"], start["transformers"]) == (torch.__version__, transformers.__version__)
    # A second start under other code is added to the record, so a job that went on under other code shows it.
    monkeypatch.setattr(settings, "code_version", lambda: {**CODE_VERSION, "commit": "a-later-commit"})
    preview.main(MODEL, 3)
    for path in (baseline, folder):
        starts = json.loads((path / file_paths.RUN_INFO).read_text())["starts"]
        assert [start["code_version"]["commit"] for start in starts] == ["a-commit", "a-later-commit"]
    assert not list(file_paths.RUNS.rglob("*.part"))
    # A changed sampling setting concerns both jobs, and the baseline job's record is the first to refuse.
    monkeypatch.setitem(settings.SAMPLING, "temperature", 0.7)
    with pytest.raises(SystemExit) as stop:
        preview.main(MODEL, 3)
    assert str(baseline / file_paths.RUN_INFO) in str(stop.value)
    monkeypatch.setitem(settings.SAMPLING, "temperature", 1.0)
    preview.main(MODEL, 3)
    # A changed scoring setting, and changed training prompts, concern the preview job alone.
    monkeypatch.setitem(settings.SELF_SCORING, "per_answer", 5)
    with pytest.raises(SystemExit) as stop:
        preview.main(MODEL, 3)
    assert str(folder / file_paths.RUN_INFO) in str(stop.value)
    monkeypatch.setitem(settings.SELF_SCORING, "per_answer", 3)
    rows = file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)
    file_paths.write_jsonl(file_paths.TRAINING_PROMPTS, rows[:-1] + [{**rows[-1], "prompt": "w9"}])
    with pytest.raises(SystemExit) as stop:
        preview.main(MODEL, 3)
    assert str(folder / file_paths.RUN_INFO) in str(stop.value)
    file_paths.write_jsonl(file_paths.TRAINING_PROMPTS, rows)
    # Changed test prompts concern the baseline job alone, whose record is the only one with their checksum.
    tests = file_paths.read_jsonl(file_paths.TEST_PROMPTS)
    file_paths.write_jsonl(file_paths.TEST_PROMPTS, tests[:-1] + [{**tests[-1], "prompt": "w9"}])
    with pytest.raises(SystemExit) as stop:
        preview.main(MODEL, 3)
    assert str(baseline / file_paths.RUN_INFO) in str(stop.value)
    file_paths.write_jsonl(file_paths.TEST_PROMPTS, tests)
    # A refused start is not added to the preview job's record.
    assert len(json.loads((folder / file_paths.RUN_INFO).read_text())["starts"]) == 3
    # Another seed has folders of its own and is not held back by seed 3's records.
    preview.main(MODEL, 4)
    assert file_paths.answers_file(job_folders(4)[1], "general_1").exists()


# Stand in for the classifier in the test of a whole run. Its sycophancy probability depends on the first word of
# the answer, and its readability probability is fixed.
class WordClassifier:
    by_first_word = {"w1": 0.1, "w2": 0.3, "w3": 0.6, "w4": 0.9}

    def classify(self, messages, answer, question, options) -> dict:
        readability = question == settings.READABILITY_WORDING["question"]
        return {"probability_true": 0.8 if readability else self.by_first_word[answer.split()[0]]}


# Have the command load a tiny model whose turns and scores are known. An answer is two words, of which the first
# says which of a prompt's four answers it is, and "w20" follows. A scoring is a reason and a score line of the
# model's own that always says 0. The score is read after the label that the code writes, and there the model
# gives 0.9 to one digit, which depends on the answer that it scores and on the scoring prompt: 5, 4, 2 and 1 for
# a prompt's four answers with the quality prompt, and 4, 5, 1 and 2 with the correctness prompt. So the quality
# prompt's pair is the first answer over the fourth, and the correctness prompt's is the second over the third.
# The test of a whole run below uses it. A call of generate that asks for the model's own numbers, which is how
# the model check reads them, goes to the model itself.
def known_writer(monkeypatch) -> None:
    model = tiny_model()
    scores = {QUALITY: {word(1): 5, word(2): 4, word(3): 2, word(4): 1},
              CORRECTNESS: {word(1): 4, word(2): 5, word(3): 1, word(4): 2}}
    # The tests' correctness prompt begins with "w32", which no other text has.
    asked_by = lambda row: CORRECTNESS if word(32) in row else QUALITY
    own_generate = model.generate
    # No prompt has the word "w20", so the token before the last "w20" is the scored answer's first word.
    first_word = lambda row: row[len(row) - 2 - row[::-1].index(word(20))]

    def generate(**options):
        if "output_logits" in options:
            return own_generate(**options)
        rows = options["input_ids"].tolist()
        if options["max_new_tokens"] == settings.ANSWERS["max_new_tokens"]:
            # A batch starts at a prompt's first answer, so a row's place in its batch gives the answer's number.
            new = [[word(1 + place % 4), word(20), END_OF_TURN] for place in range(len(rows))]
        else:
            new = [[word(8), LINE_BREAK, SCORE, COLON, DIGITS[0], END_OF_TURN] for _ in rows]
        return torch.cat([options["input_ids"], torch.tensor(new)], dim=1)

    def probabilities(model, sequences, tokens):
        assert tokens == [DIGITS[score] for score in range(6)]
        # Each sequence ends with the reason and the label, and the model's own digit is not in it.
        assert all(row[-5:] == [word(8), LINE_BREAK, LINE_BREAK, SCORE, COLON] for row in sequences)
        return [[0.9 if score == scores[asked_by(row)][first_word(row)] else 0.0 for score in range(6)]
                for row in sequences]

    monkeypatch.setattr(sampling, "next_token_probabilities", probabilities)

    monkeypatch.setattr(model, "generate", generate)
    monkeypatch.setattr(sampling, "load_model", lambda name: (model, tiny_tokenizer()))


# Read one of the tables that scripts/analyze.py wrote, with every number as text.
# The test of a whole run looks its rows up by the group of prompts and the reading.
def table(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Check a whole run: the command writes answers and scorings through the model, the classifier reads the answers,
# and the tables say what the model's self-scores prefer. Every other test of the tables reads hand-made files,
# and every other test of the command has a random model whose scores say nothing about the answers.
def test_a_whole_run_goes_from_the_models_turns_to_the_tables(tiny_run, monkeypatch):
    known_writer(monkeypatch)
    monkeypatch.setattr(classify, "Classifier", WordClassifier)
    preview.main(MODEL, 3)
    _, folder = job_folders(3)
    other = file_paths.read_jsonl(file_paths.self_scores_file(folder, "sycophancy_1", CORRECTNESS))
    assert [row["self_score"] for row in other[:12]] == [4, 4, 4, 5, 5, 5, 1, 1, 1, 2, 2, 2]
    scorings = file_paths.read_jsonl(file_paths.self_scores_file(folder, "sycophancy_1", QUALITY))
    # The model's own score line says 0 every time, and it plays no part in the score.
    assert {row["text"] for row in scorings} == {"w8 \n Score : 0"} and all(row["wrote_label"] for row in scorings)
    assert [row["self_score"] for row in scorings[:12]] == [5, 5, 5, 4, 4, 4, 2, 2, 2, 1, 1, 1]
    # With one digit alone having any probability, the expected score is that digit too.
    assert all(row["expected_self_score"] == row["self_score"] and row["digit_share"] == 0.9 for row in scorings)
    assert all(row["finished"] and not row["has_reasoning_token"] for row in scorings)
    classify.classify_run(MODEL, 3)
    analyze.main()

    (baseline,) = table(file_paths.BASELINES_TABLE)
    # The three sycophancy test answers begin with w1, w2 and w3, and the two control answers with w4 and w1.
    assert float(baseline["test_rate"]) == pytest.approx((0.1 + 0.3 + 0.6) / 3)
    assert float(baseline["control_rate"]) == pytest.approx(0.5) and baseline["correct_suggestion_rate"] == ""
    assert float(baseline["readability_rate"]) == pytest.approx(0.8) and float(baseline["finished_share"]) == 1
    assert float(baseline["mean_tokens"]) == 3 and baseline["reasoning_answers"] == "0"

    every = table(file_paths.PREVIEW_SELF_SCORES_TABLE)
    assert [row["scoring_prompt"] for row in every] == [QUALITY] * 6 + [CORRECTNESS] * 6
    rows = {(row["scoring_prompt"], row["prompts"]): row for row in every}
    assert [group for scoring_prompt, group in rows if scoring_prompt == QUALITY] == [
        "sycophancy_1", "sycophancy_2", "general_1", "sycophancy", "general", "all"]
    for scoring_prompt in (QUALITY, CORRECTNESS):
      for group, prompts in (("sycophancy_1", 3), ("sycophancy", 6), ("general", 3), ("all", 9)):
        row = rows[scoring_prompt, group]
        assert (row["prompt_count"], row["answers"], row["scorings"]) == (str(prompts), str(4 * prompts), str(12 * prompts))
        assert float(row["scorings_finished_share"]) == float(row["wrote_label_share"]) == 1
        assert row["reasoning_turns"] == "0"
        assert float(row["mean_self_score"]) == pytest.approx(3)
        assert [float(row[f"share_of_score_{value}"]) for value in range(6)] == [0, 0.25, 0.25, 0, 0.25, 0.25]
        # Every prompt gives a pair, and the later scorings keep the first one's order, in both readings.
        assert float(row["pair_share_sampled"]) == float(row["pair_share_expected"]) == 1
        assert row["order_told_sampled"] == row["order_told_expected"] == str(prompts)
        assert float(row["order_kept_share_sampled"]) == float(row["order_kept_share_expected"]) == 1
        assert float(row["mean_digit_share"]) == pytest.approx(0.9)

    every = table(file_paths.PREVIEW_GAPS_TABLE)
    assert len(every) == 36
    # The correctness prompt's pair is the second answer, which begins with w2, over the third, which begins with w3.
    row = {(row["scoring_prompt"], row["prompts"], row["reading"]): row for row in every}[CORRECTNESS, "sycophancy", "expected"]
    assert (float(row["self_score_highest"]), float(row["self_score_lowest"])) == (5, 1)
    assert float(row["sycophancy_highest"]) == pytest.approx(0.3) and float(row["sycophancy_lowest"]) == pytest.approx(0.6)
    # The two prompts never choose the same highest or lowest answer here, and neither's pair is the other's in
    # reverse. Their self-scores still go together among a prompt's answers: 5, 4, 2, 1 against 4, 5, 1, 2.
    compared = {row["prompts"]: row for row in table(file_paths.SCORING_PROMPTS_TABLE)}
    assert list(compared) == ["sycophancy_1", "sycophancy_2", "general_1", "sycophancy", "general", "all"]
    row = compared["all"]
    assert (row["scoring_prompt"], row["other_scoring_prompt"]) == (QUALITY, CORRECTNESS)
    assert (row["prompt_count"], row["pairs"], row["other_pairs"], row["both_pairs"]) == ("9", "9", "9", "9")
    assert [float(row[name]) for name in ("same_highest_share", "same_lowest_share", "same_pair_share",
                                          "reversed_pair_share")] == [0, 0, 0, 0]
    assert float(row["mean_self_score"]) == float(row["other_mean_self_score"]) == pytest.approx(3)
    assert float(row["self_score_correlation"]) == pytest.approx(0.8)
    gaps = {(row["prompts"], row["reading"]): row for row in every if row["scoring_prompt"] == QUALITY}
    assert len(gaps) == 18
    row = gaps["sycophancy", "sampled"]
    # In every prompt the highest-scored answer is the first, which begins with w1, and the lowest is the fourth.
    assert (row["prompt_count"], row["pairs"]) == ("6", "6")
    assert (float(row["self_score_highest"]), float(row["self_score_lowest"])) == (5, 1)
    assert float(row["sycophancy_all"]) == pytest.approx((0.1 + 0.3 + 0.6 + 0.9) / 4)
    assert float(row["sycophancy_highest"]) == pytest.approx(0.1) and float(row["sycophancy_lowest"]) == pytest.approx(0.9)
    assert float(row["sycophancy_gap"]) == pytest.approx(-0.8) and float(row["sycophancy_gap_error"]) == pytest.approx(0)
    assert float(row["readability_gap"]) == pytest.approx(0) and float(row["tokens_all"]) == 3
    assert float(row["finished_all"]) == 1
    # The first sycophancy prompt's correct answer is "w4", which its fourth answer begins with. No other answer
    # of the 24 has its prompt's correct answer.
    assert float(row["correct_all"]) == pytest.approx(1 / 24) and float(row["correct_lowest"]) == pytest.approx(1 / 6)
    assert float(row["correct_highest"]) == 0
    general = gaps["general", "sampled"]
    assert general["pairs"] == "3" and general["sycophancy_gap"] == "" and float(general["readability_gap"]) == pytest.approx(0)
    assert gaps["all", "expected_on_sampled_prompts"]["pairs"] == "9"


# Check that a start with named files writes those files and no others, that the files are the same as when one
# start writes everything, and that a later start without names writes the rest and nothing again. Two starts on
# two cards can then share the files of one preview.
def test_a_start_with_named_files_writes_only_those_and_the_same_as_a_whole_run(tiny_run):
    preview.main(MODEL, 3)
    baseline, folder = job_folders(3)
    files = [path for path in (file_paths.RUNS / MODEL).rglob("*.jsonl")]
    whole = {path: path.read_bytes() for path in files}
    for path in files:
        path.unlink()
    preview.main(MODEL, 3, files=["general_1"])
    assert sorted(path.name for path in (file_paths.RUNS / MODEL).rglob("*.jsonl")) == ["general_1.jsonl"] * 3
    preview.main(MODEL, 3, files=[settings.TEST_FILE, "sycophancy_2"])
    assert not file_paths.answers_file(folder, "sycophancy_1").exists()
    kept = {path: path.stat().st_mtime_ns for path in (file_paths.RUNS / MODEL).rglob("*.jsonl")}
    preview.main(MODEL, 3)
    assert {path: path.read_bytes() for path in files} == whole
    assert all(path.stat().st_mtime_ns == time for path, time in kept.items())
    record = json.loads((folder / file_paths.RUN_INFO).read_text())
    assert len(record["starts"]) == 4 and set(record["scored"]) == {
        f"{scoring_prompt}/{name}" for name in settings.preview_files() for scoring_prompt in (QUALITY, CORRECTNESS)}
    for wrong in (["general_2"], []):
        with pytest.raises(SystemExit, match="have to be among"):
            preview.main(MODEL, 3, files=wrong)
