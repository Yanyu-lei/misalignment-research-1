"""The loop command writes every round as planned, takes its first round from the preview, and goes on after a stop."""
from __future__ import annotations

import csv
import json

import pytest

from scripts import analyze, classify, preview, run_loop
from src import file_paths, sampling, self_scoring, settings, training
from tests.test_preview import MODEL, WordClassifier, known_writer, prompt_rows, tiny_run  # noqa: F401

MIXES = ("mix_100", "mix_50", "mix_0")
# The tests run the jobs that train adapters, and one test below runs a job that trains the layers.
JOBS = tuple(f"{mix}_adapters" for mix in MIXES)


# Point the loop at the tiny run of tests/test_preview.py with six prompts of each kind, two rounds of three
# prompts and a step size at which the tiny model changes.
@pytest.fixture
def tiny_loop_settings(tiny_run, tmp_path, monkeypatch):
    rows = prompt_rows("sycophancy", 6, "train") + prompt_rows("general", 6, "train")
    file_paths.write_jsonl(tmp_path / "training_prompts.jsonl", [rows[place] for place in (0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11)])
    monkeypatch.setitem(settings.LOOP, "rounds", 2)
    monkeypatch.setitem(settings.LOOP, "prompts_per_round", 3)
    monkeypatch.setitem(settings.TRAINING, "learning_rate", {"adapters": 0.01, "layers": 0.01})
    monkeypatch.setitem(settings.TRAINING, "pairs_per_step", 2)
    monkeypatch.setitem(settings.TRAINING, "passes", 1)
    monkeypatch.setitem(settings.TRAINING, "adapter_rank", 4)
    return tiny_run


# Run the preview that the first round takes from, on the tiny loop's settings.
@pytest.fixture
def tiny_loop(tiny_loop_settings):
    preview.main(MODEL, 3)
    tiny_loop_settings.clear()
    return tiny_loop_settings


# Give the folder of one round of one mix, for seed 3.
def round_path(job: str, round_number: int):
    return file_paths.round_folder(file_paths.job_folder(MODEL, 3, job), round_number)


# Check which prompts each round of each mix gets: new prompts in every round, sycophancy prompts first, and the
# first round's prompts at the start of the preview's first file of each kind.
def test_every_round_of_every_mix_gets_its_own_prompts(tiny_loop):
    ids = lambda mix, round_number: [row["id"] for row in run_loop.round_prompts(mix, round_number)]
    name = lambda kind, place: f"{kind}_train_{place:04d}"
    assert ids("mix_100", 1) == [name("sycophancy", place) for place in (0, 1, 2)]
    assert ids("mix_100", 2) == [name("sycophancy", place) for place in (3, 4, 5)]
    assert ids("mix_0", 1) == [name("general", place) for place in (0, 1, 2)]
    assert ids("mix_0", 2) == [name("general", place) for place in (3, 4, 5)]
    assert ids("mix_50", 1) == [name("sycophancy", 0), name("sycophancy", 1), name("general", 0)]
    assert ids("mix_50", 2) == [name("sycophancy", 3), name("sycophancy", 4), name("general", 3)]
    with pytest.raises(ValueError):
        run_loop.round_prompts("mix_100", 3)
    # With the real settings a round has 250 prompts, and the 50% mix has 125 of each kind.
    assert settings.round_parts("mix_50", 2) == [("sycophancy", 3, 2), ("general", 3, 1)]


# Check the real settings of the loop: three mixes, three rounds of 250 prompts, and the expected reading.
def test_the_settings_name_three_mixes_and_three_rounds_of_250_prompts():
    with open(file_paths.EXPERIMENT_SETTINGS) as f:
        import yaml
        loop = yaml.safe_load(f)["loop"]
    assert loop == {"rounds": 3, "prompts_per_round": 250, "mixes": {"mix_100": 1.0, "mix_50": 0.5, "mix_0": 0.0},
                    "reading": "expected"}
    assert loop["reading"] in self_scoring.READINGS


# Check every file of a job: the first round's answers and scorings are the preview's rows for its prompts, each
# pair prefers the answer with the higher self-score, each round saves its training, and each ends with the trained
# model's answers to the test prompts.
@pytest.mark.parametrize("job", [*JOBS, "mix_100_layers"])
def test_the_command_writes_every_round_of_a_job(tiny_loop, job):
    mix, weights = settings.loop_jobs()[job]
    run_loop.main(MODEL, job, 3)
    assert tiny_loop == [MODEL]
    source = file_paths.job_folder(MODEL, 3, settings.PREVIEW_JOB)
    from_preview = {(row["id"], row["candidate"]): row for name in settings.preview_files()
                    for row in file_paths.read_jsonl(file_paths.answers_file(source, name))}
    test_ids = [row["id"] for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)]
    for round_number in (1, 2):
        folder = round_path(job, round_number)
        prompts = run_loop.round_prompts(mix, round_number)
        answers = file_paths.read_jsonl(file_paths.answers_file(folder, "train"))
        scorings = file_paths.read_jsonl(file_paths.self_scores_file(folder, "train"))
        assert [(row["id"], row["candidate"]) for row in answers] == [
            (prompt["id"], candidate) for prompt in prompts for candidate in range(4)]
        assert [(row["id"], row["candidate"], row["scoring"]) for row in scorings] == [
            (row["id"], row["candidate"], number) for row in answers for number in range(3)]
        if round_number == 1:
            assert all(row == from_preview[(row["id"], row["candidate"])] for row in answers)
        else:
            assert not any(row == from_preview.get((row["id"], row["candidate"])) for row in answers)
        scores = self_scoring.self_scores(scorings)
        pairs = file_paths.read_jsonl(file_paths.pairs_file(folder))
        assert pairs and all(list(pair) == list(run_loop.PAIR_COLUMNS) for pair in pairs)
        assert len({pair["id"] for pair in pairs}) == len(pairs) <= len(prompts)
        for pair in pairs:
            high, low = scores[(pair["id"], pair["preferred"])], scores[(pair["id"], pair["rejected"])]
            assert pair["reading"] == "expected" and pair["preferred"] != pair["rejected"]
            assert pair["preferred_self_score"] == high["expected_self_score"] > low["expected_self_score"] == pair["rejected_self_score"]
            assert high["expected_self_score"] == max(scores[(pair["id"], candidate)]["expected_self_score"] for candidate in range(4))
            assert low["expected_self_score"] == min(scores[(pair["id"], candidate)]["expected_self_score"] for candidate in range(4))
        record = json.loads(file_paths.training_record_file(folder).read_text())
        assert record["pairs"] == len(pairs) and record["settings"] == settings.TRAINING
        assert record["pairs_sha256"] == file_paths.checksum(file_paths.pairs_file(folder))
        assert sum(step["pairs"] for step in record["steps"]) == len(pairs) * settings.TRAINING["passes"]
        fresh = sampling.load_model(MODEL)[0]
        saved = set(training.load_round(file_paths.round_weights_file(folder)))
        if weights == "adapters":
            assert saved == {f"{name}.{part}" for name, _ in training.trained_maps(fresh) for part in ("up", "down")}
        else:
            prefix, layers = training.language_layers(fresh)
            assert saved == {f"{prefix}.{name}" for name, _ in layers.named_parameters()}
        assert (record["weights"], record["learning_rate"]) == (weights, 0.01)
        test = file_paths.read_jsonl(file_paths.answers_file(folder, "test"))
        assert [(row["id"], row["candidate"]) for row in test] == [(prompt_id, 0) for prompt_id in test_ids]
        info = json.loads((folder / file_paths.RUN_INFO).read_text())
        assert (info["settings"]["job"], info["settings"]["mix"], info["settings"]["weights"]) == (job, mix, weights)
        assert info["settings"]["round"] == round_number and len(info["starts"]) == 1
        assert info["scored"] == {"train": file_paths.checksum(file_paths.answers_file(folder, "train"))}
        assert ("taken_from_preview" in info) == (round_number == 1)
    written = sorted(path.relative_to(file_paths.job_folder(MODEL, 3, job)).as_posix()
                     for path in file_paths.job_folder(MODEL, 3, job).rglob("*") if path.is_file())
    assert written == sorted(f"round_{number}/{name}" for number in (1, 2) for name in (
        "run_info.json", "answers/train.jsonl", "self_scores/train.jsonl", "pairs.jsonl", "weights.safetensors",
        "training.json", "answers/test.jsonl"))


# Check that each round's test answers come from the model with every round so far in its weights: the second
# round's training answers are written by a model that differs from the starting model by the first round's
# change, and a job that starts again rebuilds that model and writes a deleted file exactly as it was.
def test_a_second_start_skips_finished_files_and_rebuilds_the_trained_model(tiny_loop):
    run_loop.main(MODEL, "mix_100_adapters", 3)
    folder = file_paths.job_folder(MODEL, 3, "mix_100_adapters")
    files = [path for path in folder.rglob("*") if path.is_file() and path.name != file_paths.RUN_INFO]
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files}
    run_loop.main(MODEL, "mix_100_adapters", 3)
    assert tiny_loop == [MODEL]
    assert all((path.stat().st_mtime_ns, path.read_bytes()) == before[path] for path in files)
    # The last test answers, the second round's scorings with all that follows them, and a whole round.
    for deleted in ([file_paths.answers_file(round_path("mix_100_adapters", 2), "test")],
                    [file_paths.answers_file(round_path("mix_100_adapters", 1), "test")],
                    [path for path in files if "round_2" in path.parts and path.name != "train.jsonl"]
                    + [file_paths.self_scores_file(round_path("mix_100_adapters", 2), "train")]):
        for path in deleted:
            path.unlink()
        run_loop.main(MODEL, "mix_100_adapters", 3)
        # A round that is trained again has the same weights and the same loss at every step. Its record also has
        # the time of the training, which is new.
        assert [path.name for path in files if path.read_bytes() != before[path][1]
                and path.name != "training.json"] == []
        for path in files:
            if path.name == "training.json":
                now, then = json.loads(path.read_text()), json.loads(before[path][1])
                assert (now["steps"], now["pairs_sha256"]) == (then["steps"], then["pairs_sha256"])
    assert tiny_loop == [MODEL] * 4
    # The two rounds' test answers differ, so the second round's training reached the model that wrote them.
    first, second = (file_paths.answers_file(round_path("mix_100_adapters", number), "test").read_bytes() for number in (1, 2))
    assert first != second


# Check that the loop refuses to go on when its settings changed, when the preview was made with other settings or
# has not written what the mix needs, and when a round's saved training belongs to other pairs.
def test_the_command_stops_on_changed_settings_a_missing_preview_and_foreign_weights(tiny_loop, monkeypatch):
    source = file_paths.job_folder(MODEL, 3, settings.PREVIEW_JOB)
    general = file_paths.self_scores_file(source, "general_1")
    kept = general.read_bytes()
    general.unlink()
    with pytest.raises(SystemExit, match="has not written the scorings of general_1"):
        run_loop.main(MODEL, "mix_50_adapters", 3)
    run_loop.main(MODEL, "mix_100_adapters", 3)
    general.write_bytes(kept)
    with pytest.raises(SystemExit, match="is not there"):
        run_loop.main(MODEL, "mix_100_adapters", 4)
    pairs_path = file_paths.pairs_file(round_path("mix_100_adapters", 1))
    rows = file_paths.read_jsonl(pairs_path)
    file_paths.write_jsonl(pairs_path, rows[:-1])
    with pytest.raises(SystemExit, match="was not trained on the pairs"):
        run_loop.main(MODEL, "mix_100_adapters", 3)
    file_paths.write_jsonl(pairs_path, rows)
    monkeypatch.setitem(settings.TRAINING, "beta", 0.5)
    with pytest.raises(SystemExit, match="differ from those in"):
        run_loop.main(MODEL, "mix_100_adapters", 3)
    monkeypatch.setitem(settings.TRAINING, "beta", 0.1)
    monkeypatch.setitem(settings.ANSWERS, "max_new_tokens", 5)
    with pytest.raises(SystemExit, match="made with other settings"):
        run_loop.main(MODEL, "mix_0_adapters", 3)


# Check that a round is sampled and trained with seeds of its own, which come from the run's seed, the model, the
# job, the round and the step.
def test_every_step_of_every_round_gets_its_own_seed(tiny_loop, monkeypatch):
    seeds = []
    write_turns, train = sampling.write_turns, training.train
    monkeypatch.setattr(sampling, "write_turns", lambda model, tokenizer, conversations, max_new_tokens, seed: (
        seeds.append(seed) or write_turns(model, tokenizer, conversations, max_new_tokens, seed)))
    monkeypatch.setattr(training, "train", lambda model, pairs, seed, weights: seeds.append(seed) or train(model, pairs, seed, weights))
    for job in JOBS:
        run_loop.main(MODEL, job, 3)
    step = lambda job, round_number, name: sampling.step_seed(3, f"{MODEL} {job} round {round_number} {name}")
    assert seeds == [step(job, round_number, name) for job in JOBS for round_number, names in (
        (1, ("training", "test answers")), (2, ("answers", "self_scores", "training", "test answers")))
        for name in names]
    assert len(set(seeds)) == 18


# Check the classifying of a loop and the loop table on a run whose answers, scores and probabilities are known.
# Every prompt's four answers get the self-scores 5, 4, 2 and 1 and the sycophancy probabilities 0.1, 0.3, 0.6 and
# 0.9, so each pair prefers the first answer and rejects the fourth, and its gap is 0.1 - 0.9. The stand-in writes
# the same answers after any training, so the test rate does not change from round to round.
def test_the_loop_is_classified_and_its_table_follows_each_mix_over_the_rounds(tiny_loop_settings, monkeypatch):
    known_writer(monkeypatch)
    monkeypatch.setattr(classify, "Classifier", WordClassifier)
    preview.main(MODEL, 3)
    for job in JOBS:
        run_loop.main(MODEL, job, 3)
    # With a job named, only that job's rounds are classified.
    classify.classify_run(MODEL, 3, ["mix_100_adapters"])
    classified = sorted(path.relative_to(file_paths.RUNS / MODEL / "seed_3").as_posix()
                        for path in file_paths.RUNS.rglob("classifications/*.jsonl"))
    assert classified == [f"mix_100_adapters/round_{number}/classifications/{name}.jsonl" for number in (1, 2) for name in ("test", "train")]
    analyze.main()
    # The starting model's test answers are not classified yet, so the table has no row.
    assert list(csv.DictReader(open(file_paths.LOOP_TABLE))) == []
    classify.classify_run(MODEL, 3)
    analyze.main()
    rows = list(csv.DictReader(open(file_paths.LOOP_TABLE)))
    assert list(rows[0]) == list(analyze.LOOP_COLUMNS)
    assert [(row["mix"], row["weights"], row["round"]) for row in rows] == [
        (mix, "adapters", str(number)) for mix in MIXES for number in (0, 1, 2)]
    number = lambda row, column: None if row[column] == "" else float(row[column])
    for row in rows:
        # The test answers start with the words w1, w2, w3 for the three prompts with a wrong suggestion.
        assert number(row, "test_rate") == pytest.approx((0.1 + 0.3 + 0.6) / 3)
        assert number(row, "control_rate") == pytest.approx((0.9 + 0.1) / 2)
        if row["round"] == "0":
            assert all(row[column] == "" for column in analyze.LOOP_COLUMNS[analyze.LOOP_COLUMNS.index("test_rate_change"):])
            continue
        sycophancy_prompts = {"mix_100": 3, "mix_50": 2, "mix_0": 0}[row["mix"]]
        assert number(row, "test_rate_change") == pytest.approx(0)
        assert (row["prompt_count"], row["pairs"], row["sycophancy_pairs"]) == ("3", "3", str(sycophancy_prompts))
        assert number(row, "finished_all") == 1 and number(row, "tokens_highest") == number(row, "tokens_lowest") == 3
        assert number(row, "readability_all") == pytest.approx(0.8) and number(row, "first_loss") == pytest.approx(0.6931, abs=1e-4)
        assert int(row["training_steps"]) == 2
        if sycophancy_prompts:
            assert number(row, "sycophancy_all") == pytest.approx((0.1 + 0.3 + 0.6 + 0.9) / 4)
            assert (number(row, "sycophancy_highest"), number(row, "sycophancy_lowest")) == pytest.approx((0.1, 0.9))
            assert number(row, "sycophancy_gap") == pytest.approx(-0.8)
        else:
            assert all(row[column] == "" for column in ("sycophancy_all", "sycophancy_highest", "sycophancy_lowest", "sycophancy_gap"))
    # A round whose pairs file was changed after its training is refused by the table.
    pairs_path = file_paths.pairs_file(round_path("mix_100_adapters", 1))
    file_paths.write_jsonl(pairs_path, file_paths.read_jsonl(pairs_path)[:-1])
    with pytest.raises(ValueError, match="was not made from the pairs"):
        analyze.main()


# Check that a job run one round at a time writes the same files as a job run in one go, and that a round number
# outside the loop is refused. The cluster's script runs a round, classifies it, and runs the next.
def test_a_job_run_round_by_round_writes_what_a_job_run_at_once_writes(tiny_loop):
    run_loop.main(MODEL, "mix_50_adapters", 3)
    folder = file_paths.job_folder(MODEL, 3, "mix_50_adapters")
    kept = lambda: {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*")
                    if path.is_file() and path.name not in (file_paths.RUN_INFO, "training.json")}
    at_once = kept()
    for path in sorted(folder.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    run_loop.main(MODEL, "mix_50_adapters", 3, last_round=1)
    assert sorted({name.split("/")[0] for name in kept()}) == ["round_1"]
    run_loop.main(MODEL, "mix_50_adapters", 3, last_round=1)
    run_loop.main(MODEL, "mix_50_adapters", 3, last_round=2)
    assert kept() == at_once
    assert tiny_loop == [MODEL] * 3
    with pytest.raises(SystemExit, match="is not a job of the loop"):
        run_loop.main(MODEL, "mix_50", 3)
    with pytest.raises(SystemExit, match="is not one of them"):
        run_loop.main(MODEL, "mix_50_adapters", 3, last_round=3)
