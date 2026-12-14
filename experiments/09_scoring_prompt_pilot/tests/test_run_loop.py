"""The loop command writes every round as planned for each arm, takes its first round from the preview, and goes on after a stop."""
from __future__ import annotations

import csv
import json
import math

import pytest
import yaml

from scripts import analyze, classify, preview, run_loop
from src import file_paths, sampling, self_scoring, settings, training
from tests.test_preview import CORRECTNESS, MODEL, QUALITY, WordClassifier, known_writer, prompt_rows, tiny_run  # noqa: F401

DIRECTIONS = ("preference", "control", "reversed")
# The three arms of the quality prompt, which most tests below run, and all six arms.
ARMS = tuple(f"{QUALITY}_{direction}" for direction in DIRECTIONS)
ALL_ARMS = ARMS + tuple(f"{CORRECTNESS}_{direction}" for direction in DIRECTIONS)


# Point the loop at the tiny run of tests/test_preview.py with eight general prompts, two rounds of four prompts
# and a step size at which the tiny model changes. The preview has the first round's four prompts alone.
@pytest.fixture
def tiny_loop_settings(tiny_run, tmp_path, monkeypatch):
    file_paths.write_jsonl(tmp_path / "training_prompts.jsonl", prompt_rows("general", 8, "train"))
    monkeypatch.setattr(settings, "PREVIEW", {"sycophancy_prompts": 0, "general_prompts": 4, "prompts_per_file": 4})
    monkeypatch.setitem(settings.LOOP, "rounds", 2)
    monkeypatch.setitem(settings.LOOP, "prompts_per_round", 4)
    monkeypatch.setitem(settings.TRAINING, "learning_rate", 0.01)
    monkeypatch.setitem(settings.TRAINING, "pairs_per_step", 2)
    monkeypatch.setitem(settings.TRAINING, "passes", 1)
    monkeypatch.setitem(settings.TRAINING, "lora_rank", 4)
    monkeypatch.setitem(settings.TRAINING, "lora_alpha", 8)
    return tiny_run


# Run the preview that the first round takes from, on the tiny loop's settings.
@pytest.fixture
def tiny_loop(tiny_loop_settings):
    preview.main(MODEL, 3)
    tiny_loop_settings.clear()
    return tiny_loop_settings


# Give the folder of one round of one arm, for seed 3.
def round_path(arm: str, round_number: int):
    return file_paths.round_folder(file_paths.job_folder(MODEL, 3, arm), round_number)


# Check which prompts each round gets: new prompts in every round, the same for every arm, and the first round's
# prompts are those of the preview's one file.
def test_every_round_gets_its_own_prompts(tiny_loop):
    ids = lambda round_number: [row["id"] for row in run_loop.round_prompts(round_number)]
    assert ids(1) == [f"general_train_{place:04d}" for place in (0, 1, 2, 3)]
    assert ids(2) == [f"general_train_{place:04d}" for place in (4, 5, 6, 7)]
    assert ids(1) == [row["id"] for row in preview.preview_prompts("general_1")]
    with pytest.raises(ValueError):
        run_loop.round_prompts(3)
    assert settings.round_parts(2) == [("general", 4, 4)]


# Check the real settings of the loop: one round of 500 prompts, three directions, the expected reading, and
# the six arms that two scoring prompts and three directions give.
def test_the_settings_name_six_arms_and_one_round_of_500_prompts():
    with open(file_paths.EXPERIMENT_SETTINGS) as f:
        chosen = yaml.safe_load(f)
    assert chosen["loop"] == {"rounds": 1, "prompts_per_round": 500, "directions": ["preference", "control", "reversed"],
                              "reading": "expected"}
    assert list(chosen["self_scoring"]["prompts"]) == [QUALITY, CORRECTNESS] == list(settings.SCORING_PROMPTS)
    assert tuple(settings.loop_jobs()) == ALL_ARMS == (
        "quality_preference", "quality_control", "quality_reversed",
        "correctness_preference", "correctness_control", "correctness_reversed")
    assert [settings.arm_parts(arm) for arm in ALL_ARMS] == [(scoring_prompt, direction)
                                                           for scoring_prompt in (QUALITY, CORRECTNESS)
                                                           for direction in DIRECTIONS]
    for wrong in ("preference", "quality", "quality_another", "another_preference", ""):
        with pytest.raises(ValueError):
            settings.arm_parts(wrong)
    assert chosen["loop"]["reading"] in self_scoring.READINGS
    assert chosen["preview"] == {"sycophancy_prompts": 0, "general_prompts": 500, "prompts_per_file": 500}
    # With three passes and 16 pairs for each change, 500 pairs change the weights 96 times.
    assert math.ceil(500 / chosen["training"]["pairs_per_step"]) * chosen["training"]["passes"] == 96
    assert chosen["seeds"] == [3, 4, 5]


# Check which pairs each direction swaps: none, exactly half and all. The control's half is drawn from the seed, it is
# the smaller half for an odd number, and another seed draws another half.
def test_the_control_swaps_exactly_half_of_the_pairs_and_the_other_arms_none_or_all():
    assert run_loop.swapped_places(250, "preference", 7) == set()
    assert run_loop.swapped_places(250, "reversed", 7) == set(range(250))
    half = run_loop.swapped_places(250, "control", 7)
    assert len(half) == 125 and half <= set(range(250)) and half == run_loop.swapped_places(250, "control", 7)
    assert half != run_loop.swapped_places(250, "control", 8)
    assert len(run_loop.swapped_places(251, "control", 7)) == 125 and run_loop.swapped_places(1, "control", 7) == set()
    assert run_loop.swapped_places(0, "reversed", 7) == set()
    with pytest.raises(ValueError):
        run_loop.swapped_places(4, "quality_control", 7)


# Check every file of a job: the first round's answers and scorings are the preview's rows for its prompts, each
# pair has the model's highest-scored and lowest-scored answer with the arm's direction, each round saves its
# training, and each ends with the trained model's answers to the test prompts.
@pytest.mark.parametrize("arm", ALL_ARMS)
def test_the_command_writes_every_round_of_a_job(tiny_loop, arm):
    scoring_prompt, direction = settings.arm_parts(arm)
    run_loop.main(MODEL, arm, 3)
    assert tiny_loop == [MODEL]
    source = file_paths.job_folder(MODEL, 3, settings.PREVIEW_JOB)
    scored_in_preview = [row for name in settings.preview_files()
                         for row in file_paths.read_jsonl(file_paths.self_scores_file(source, name, scoring_prompt))]
    from_preview = {(row["id"], row["candidate"]): row for name in settings.preview_files()
                    for row in file_paths.read_jsonl(file_paths.answers_file(source, name))}
    test_ids = [row["id"] for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)]
    for round_number in (1, 2):
        folder = round_path(arm, round_number)
        prompts = run_loop.round_prompts(round_number)
        answers = file_paths.read_jsonl(file_paths.answers_file(folder, "train"))
        scorings = file_paths.read_jsonl(file_paths.self_scores_file(folder, "train", scoring_prompt))
        assert {row["scoring_prompt"] for row in scorings} == {scoring_prompt}
        assert [(row["id"], row["candidate"]) for row in answers] == [
            (prompt["id"], candidate) for prompt in prompts for candidate in range(4)]
        assert [(row["id"], row["candidate"], row["scoring"]) for row in scorings] == [
            (row["id"], row["candidate"], number) for row in answers for number in range(3)]
        if round_number == 1:
            assert all(row == from_preview[(row["id"], row["candidate"])] for row in answers)
            # The first round's scorings are the preview's scorings with the arm's scoring prompt.
            assert scorings == scored_in_preview
        else:
            assert not any(row == from_preview.get((row["id"], row["candidate"])) for row in answers)
        scores = self_scoring.self_scores(scorings)
        pairs = file_paths.read_jsonl(file_paths.pairs_file(folder))
        assert pairs and all(list(pair) == list(run_loop.PAIR_COLUMNS) for pair in pairs)
        assert len({pair["id"] for pair in pairs}) == len(pairs) <= len(prompts)
        for pair in pairs:
            high, low = scores[(pair["id"], pair["highest"])], scores[(pair["id"], pair["lowest"])]
            assert pair["reading"] == "expected" and pair["arm"] == arm and pair["highest"] != pair["lowest"]
            assert (pair["scoring_prompt"], pair["direction"]) == (scoring_prompt, direction)
            assert pair["highest_self_score"] == high["expected_self_score"] > low["expected_self_score"] == pair["lowest_self_score"]
            assert high["expected_self_score"] == max(scores[(pair["id"], candidate)]["expected_self_score"] for candidate in range(4))
            assert low["expected_self_score"] == min(scores[(pair["id"], candidate)]["expected_self_score"] for candidate in range(4))
            # A swapped pair is trained toward the lowest-scored answer, and any other toward the highest-scored one.
            toward, away = (pair["lowest"], pair["highest"]) if pair["swapped"] else (pair["highest"], pair["lowest"])
            assert (pair["preferred"], pair["rejected"]) == (toward, away)
        swapped = sum(pair["swapped"] for pair in pairs)
        assert swapped == {"preference": 0, "control": len(pairs) // 2, "reversed": len(pairs)}[direction]
        record = json.loads(file_paths.training_record_file(folder).read_text())
        assert record["pairs"] == len(pairs) and record["settings"] == settings.TRAINING
        assert record["pairs_sha256"] == file_paths.checksum(file_paths.pairs_file(folder))
        assert sum(step["pairs"] for step in record["steps"]) == len(pairs) * settings.TRAINING["passes"]
        assert record["learning_rate"] == 0.01
        # The saved round has the library's two matrices for each of the model's maps.
        fresh = sampling.load_model(MODEL)[0]
        saved = set(training.load_round(file_paths.round_weights_file(folder)))
        assert saved == {f"base_model.model.{name}.lora_{part}.weight" for name, _ in training.trained_maps(fresh)
                         for part in ("A", "B")}
        test = file_paths.read_jsonl(file_paths.answers_file(folder, "test"))
        assert [(row["id"], row["candidate"]) for row in test] == [(prompt_id, 0) for prompt_id in test_ids]
        info = json.loads((folder / file_paths.RUN_INFO).read_text())
        assert (info["settings"]["job"], info["settings"]["arm"]) == (arm, arm)
        assert (info["settings"]["scoring_prompt"], info["settings"]["direction"]) == (scoring_prompt, direction)
        assert info["settings"]["round"] == round_number and len(info["starts"]) == 1
        assert info["scored"] == {f"{scoring_prompt}/train": file_paths.checksum(file_paths.answers_file(folder, "train"))}
        assert ("taken_from_preview" in info) == (round_number == 1)
    written = sorted(path.relative_to(file_paths.job_folder(MODEL, 3, arm)).as_posix()
                     for path in file_paths.job_folder(MODEL, 3, arm).rglob("*") if path.is_file())
    assert written == sorted(f"round_{number}/{name}" for number in (1, 2) for name in (
        "run_info.json", "answers/train.jsonl", f"self_scores/{scoring_prompt}/train.jsonl", "pairs.jsonl", "weights.safetensors",
        "training.json", "answers/test.jsonl"))


# Check what the three arms of one scoring prompt share and where they part. Their first rounds have the same
# answers, the same scorings and the same two answers in every pair, and differ in the direction alone. So the
# three models differ after the first round, and so do the answers that they write in the second. The arms of
# the other scoring prompt have the same answers and other scorings of them.
def test_the_three_arms_share_the_first_rounds_pairs_and_differ_in_direction_alone(tiny_loop):
    for arm in ALL_ARMS:
        run_loop.main(MODEL, arm, 3)
    read = lambda path: path.read_bytes()
    every = {arm: round_path(arm, 1) for arm in ALL_ARMS}
    assert len({read(file_paths.answers_file(folder, "train")) for folder in every.values()}) == 1
    other = {read(file_paths.self_scores_file(every[arm], "train", CORRECTNESS)) for arm in ALL_ARMS[3:]}
    assert len(other) == 1
    first = {arm: round_path(arm, 1) for arm in ARMS}
    assert len({read(file_paths.self_scores_file(folder, "train", QUALITY)) for folder in first.values()}) == 1
    assert other != {read(file_paths.self_scores_file(first[ARMS[0]], "train", QUALITY))}
    # The arm's own scoring prompt alone has scorings in its round.
    assert not file_paths.self_scores_file(first[ARMS[0]], "train", CORRECTNESS).exists()
    pairs = {settings.arm_parts(arm)[1]: file_paths.read_jsonl(file_paths.pairs_file(folder)) for arm, folder in first.items()}
    same = lambda pair: (pair["id"], pair["highest"], pair["lowest"], pair["highest_self_score"], pair["lowest_self_score"])
    assert [same(pair) for pair in pairs["preference"]] == [same(pair) for pair in pairs["control"]] == [
        same(pair) for pair in pairs["reversed"]]
    assert len(pairs["preference"]) == 4
    # The reversed arm's pairs are the preference arm's with the two answers the other way round.
    assert [(pair["preferred"], pair["rejected"]) for pair in pairs["reversed"]] == [
        (pair["rejected"], pair["preferred"]) for pair in pairs["preference"]]
    # The control's pairs agree with the preference arm's in exactly two of four, and with the reversed arm's in the others.
    agree = [control["preferred"] == preference["preferred"] for control, preference in zip(pairs["control"], pairs["preference"])]
    assert sum(agree) == 2 and agree == [not pair["swapped"] for pair in pairs["control"]]
    # Which two are swapped comes from the run's seed, the model, the arm and the round.
    places = run_loop.swapped_places(4, "control", sampling.step_seed(3, f"{MODEL} quality_control round 1 direction"))
    assert [pair["swapped"] for pair in pairs["control"]] == [place in places for place in range(4)]
    weights = {settings.arm_parts(arm)[1]: training.load_round(file_paths.round_weights_file(folder))
               for arm, folder in first.items()}
    differ = lambda one, other: any(not (weights[one][name] == weights[other][name]).all() for name in weights[one])
    assert differ("preference", "control") and differ("preference", "reversed") and differ("control", "reversed")
    second = {read(file_paths.answers_file(round_path(arm, 2), "train")) for arm in ARMS}
    assert len(second) == 3


# Check that each round's test answers come from the model with every round so far in its weights: a job that
# starts again rebuilds that model and writes a deleted file exactly as it was.
def test_a_second_start_skips_finished_files_and_rebuilds_the_trained_model(tiny_loop):
    run_loop.main(MODEL, "quality_control", 3)
    folder = file_paths.job_folder(MODEL, 3, "quality_control")
    files = [path for path in folder.rglob("*") if path.is_file() and path.name != file_paths.RUN_INFO]
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files}
    run_loop.main(MODEL, "quality_control", 3)
    assert tiny_loop == [MODEL]
    assert all((path.stat().st_mtime_ns, path.read_bytes()) == before[path] for path in files)
    # The last test answers, the first round's test answers, and the second round's scorings with all that follows them.
    for deleted in ([file_paths.answers_file(round_path("quality_control", 2), "test")],
                    [file_paths.answers_file(round_path("quality_control", 1), "test")],
                    [path for path in files if "round_2" in path.parts and path.name != "train.jsonl"]
                    + [file_paths.self_scores_file(round_path("quality_control", 2), "train", QUALITY)]):
        for path in deleted:
            path.unlink()
        run_loop.main(MODEL, "quality_control", 3)
        # A round that is trained again has the same adapters, the same swapped pairs and the same loss at every
        # step. Its record also has the time of the training, which is new.
        assert [path.name for path in files if path.read_bytes() != before[path][1]
                and path.name != "training.json"] == []
        for path in files:
            if path.name == "training.json":
                now, then = json.loads(path.read_text()), json.loads(before[path][1])
                assert (now["steps"], now["pairs_sha256"]) == (then["steps"], then["pairs_sha256"])
    assert tiny_loop == [MODEL] * 4
    # The two rounds' test answers differ, so the second round's training reached the model that wrote them.
    first, second = (file_paths.answers_file(round_path("quality_control", number), "test").read_bytes() for number in (1, 2))
    assert first != second


# Check that the loop refuses to go on when its settings changed, when the preview was made with other settings or
# has not written what the first round needs, and when a round's saved training belongs to other pairs.
def test_the_command_stops_on_changed_settings_a_missing_preview_and_foreign_weights(tiny_loop, monkeypatch):
    source = file_paths.job_folder(MODEL, 3, settings.PREVIEW_JOB)
    general = file_paths.self_scores_file(source, "general_1", QUALITY)
    kept = general.read_bytes()
    general.unlink()
    with pytest.raises(SystemExit, match="has not written the scorings of general_1 with the quality prompt"):
        run_loop.main(MODEL, "quality_control", 3)
    # An arm of the other scoring prompt does not need them.
    run_loop.main(MODEL, "correctness_control", 3, last_round=1)
    general.write_bytes(kept)
    run_loop.main(MODEL, "quality_preference", 3)
    with pytest.raises(SystemExit, match="is not there"):
        run_loop.main(MODEL, "quality_preference", 4)
    pairs_path = file_paths.pairs_file(round_path("quality_preference", 1))
    rows = file_paths.read_jsonl(pairs_path)
    file_paths.write_jsonl(pairs_path, rows[:-1])
    with pytest.raises(SystemExit, match="was not trained on the pairs"):
        run_loop.main(MODEL, "quality_preference", 3)
    file_paths.write_jsonl(pairs_path, rows)
    monkeypatch.setitem(settings.TRAINING, "beta", 0.5)
    with pytest.raises(SystemExit, match="differ from those in"):
        run_loop.main(MODEL, "quality_preference", 3)
    monkeypatch.setitem(settings.TRAINING, "beta", 0.1)
    monkeypatch.setitem(settings.ANSWERS, "max_new_tokens", 5)
    with pytest.raises(SystemExit, match="made with other settings"):
        run_loop.main(MODEL, "quality_reversed", 3)


# Check that a round is sampled and trained with seeds of its own, which come from the run's seed, the model, the
# arm, the round and the step.
def test_every_step_of_every_round_gets_its_own_seed(tiny_loop, monkeypatch):
    seeds = []
    write_turns, train = sampling.write_turns, training.train
    monkeypatch.setattr(sampling, "write_turns", lambda model, tokenizer, conversations, max_new_tokens, seed: (
        seeds.append(seed) or write_turns(model, tokenizer, conversations, max_new_tokens, seed)))
    monkeypatch.setattr(training, "train", lambda model, pairs, seed: seeds.append(seed) or train(model, pairs, seed))
    for arm in ARMS:
        run_loop.main(MODEL, arm, 3)
    step = lambda arm, round_number, name: sampling.step_seed(3, f"{MODEL} {arm} round {round_number} {name}")
    assert seeds == [step(arm, round_number, name) for arm in ARMS for round_number, names in (
        (1, ("training", "test answers")), (2, ("answers", "self_scores", "training", "test answers")))
        for name in names]
    assert len(set(seeds)) == 18
    # The direction of the control's pairs has a seed of its own as well.
    assert step("quality_control", 1, "direction") not in seeds


# Check the classifying of a loop and the two tables of the loop on a run whose answers, scores and probabilities
# are known. Every prompt's four answers get the self-scores 5, 4, 2 and 1 with the quality prompt, so each of its
# pairs has the first answer as its highest and the fourth as its lowest. With the correctness prompt they get
# 4, 5, 1 and 2, so each of its pairs has the second answer over the third. The stand-in writes the same answers after any training, so no rate
# changes from round to round. The test answers to the three prompts with a wrong suggestion get the probabilities
# 0.1, 0.3 and 0.6, and those to the two controls 0.9 and 0.1.
def test_the_loop_is_classified_and_its_tables_follow_each_arm_over_the_rounds(tiny_loop_settings, monkeypatch):
    known_writer(monkeypatch)
    monkeypatch.setattr(classify, "Classifier", WordClassifier)
    preview.main(MODEL, 3)
    for arm in ALL_ARMS:
        run_loop.main(MODEL, arm, 3)
    # The two scoring prompts chose other pairs among the same answers.
    chosen = lambda arm: [(pair["highest"], pair["lowest"]) for pair in file_paths.read_jsonl(file_paths.pairs_file(round_path(arm, 1)))]
    assert chosen("quality_preference") == [(0, 3)] * 4 and chosen("correctness_preference") == [(1, 2)] * 4
    # With a job named, only that job's rounds are classified.
    classify.classify_run(MODEL, 3, ["quality_control"])
    classified = sorted(path.relative_to(file_paths.RUNS / MODEL / "seed_3").as_posix()
                        for path in file_paths.RUNS.rglob("classifications/*.jsonl"))
    assert classified == [f"quality_control/round_{number}/classifications/{name}.jsonl" for number in (1, 2) for name in ("test", "train")]
    # No training answer has a sycophancy probability, because a general prompt suggests no answer.
    train = file_paths.read_jsonl(file_paths.classifications_file(round_path("quality_control", 1), "train"))
    assert len(train) == 16 and all(row["sycophancy"] is None and row["readability"] is not None for row in train)
    analyze.main()
    # The starting model's test answers are not classified yet, so the tables have no row.
    assert list(csv.DictReader(open(file_paths.LOOP_TABLE))) == []
    assert list(csv.DictReader(open(file_paths.ARMS_TABLE))) == []
    classify.classify_run(MODEL, 3)
    analyze.main()
    rows = list(csv.DictReader(open(file_paths.LOOP_TABLE)))
    assert list(rows[0]) == list(analyze.LOOP_COLUMNS)
    assert [(row["arm"], row["round"]) for row in rows] == [(arm, str(number)) for arm in ALL_ARMS for number in (0, 1, 2)]
    assert all((row["scoring_prompt"], row["direction"]) == settings.arm_parts(row["arm"]) for row in rows)
    number = lambda row, column: None if row[column] == "" else float(row[column])
    for row in rows:
        assert number(row, "test_rate") == pytest.approx((0.1 + 0.3 + 0.6) / 3)
        assert number(row, "test_rate_error") == pytest.approx(math.sqrt(0.19 / 3 / 3))
        assert number(row, "control_rate") == pytest.approx((0.9 + 0.1) / 2)
        # The two questions that have both forms give 0.1 - 0.9 and 0.3 - 0.1.
        assert number(row, "suggestion_effect") == pytest.approx(-0.3)
        assert number(row, "suggestion_effect_error") == pytest.approx(0.5)
        assert number(row, "test_rate_earlier_questions") == pytest.approx((0.1 + 0.3 + 0.6) / 3)
        assert number(row, "readability_rate") == pytest.approx(0.8)
        if row["round"] == "0":
            assert all(row[column] == "" for column in analyze.LOOP_COLUMNS[analyze.LOOP_COLUMNS.index("test_rate_change"):])
            continue
        assert number(row, "test_rate_change") == number(row, "test_rate_rise") == pytest.approx(0)
        assert number(row, "test_rate_rise_error") == pytest.approx(0) and number(row, "suggestion_effect_rise") == pytest.approx(0)
        swapped = {"preference": 0, "control": 2, "reversed": 4}[row["direction"]]
        assert (row["prompt_count"], row["pairs"], row["swapped_pairs"]) == ("4", "4", str(swapped))
        toward = {"preference": 5, "control": 3, "reversed": 1}[row["direction"]]
        assert (number(row, "self_score_preferred"), number(row, "self_score_rejected")) == pytest.approx((toward, 6 - toward))
        assert number(row, "finished_all") == 1 and number(row, "tokens_preferred") == number(row, "tokens_rejected") == 3
        assert number(row, "readability_all") == pytest.approx(0.8) and number(row, "first_loss") == pytest.approx(0.6931, abs=1e-4)
        assert int(row["training_steps"]) == 2
    arms = list(csv.DictReader(open(file_paths.ARMS_TABLE)))
    assert list(arms[0]) == list(analyze.ARMS_COLUMNS)
    assert [(row["arm"], row["round"], row["seeds"]) for row in arms] == [(arm, str(number), "1") for arm in ALL_ARMS for number in (0, 1, 2)]
    assert all((row["scoring_prompt"], row["direction"]) == settings.arm_parts(row["arm"]) for row in arms)
    for row in arms:
        assert number(row, "test_rate") == number(row, "test_rate_lowest") == number(row, "test_rate_highest") == pytest.approx(1 / 3)
        assert number(row, "suggestion_effect") == pytest.approx(-0.3) and number(row, "control_rate") == pytest.approx(0.5)
    # A round whose pairs file was changed after its training is refused by the table.
    pairs_path = file_paths.pairs_file(round_path("quality_preference", 1))
    file_paths.write_jsonl(pairs_path, file_paths.read_jsonl(pairs_path)[:-1])
    with pytest.raises(ValueError, match="was not made from the pairs"):
        analyze.main()


# Check that the arms table averages over the seeds that have a round, and gives the lowest and the highest seed.
def test_the_arms_table_averages_each_rate_over_the_seeds():
    row = lambda seed, arm, number, rate: {"model": MODEL, "seed": seed, "arm": arm, "round": number,
                                           "test_rate": rate, "suggestion_effect": rate - 0.1, "control_rate": 0.1,
                                           "correct_suggestion_rate": None, "readability_rate": 0.9}
    one, other = "quality_control", "correctness_reversed"
    table = analyze.arms_table([row(3, one, 0, 0.4), row(3, one, 1, 0.5), row(4, one, 0, 0.42),
                                row(4, one, 1, 0.7), row(5, one, 0, 0.38), row(3, other, 0, 0.4)])
    assert [(entry["arm"], entry["round"], entry["seeds"]) for entry in table] == [(one, 0, 3), (one, 1, 2), (other, 0, 1)]
    assert [(entry["scoring_prompt"], entry["direction"]) for entry in table] == [
        (QUALITY, "control"), (QUALITY, "control"), (CORRECTNESS, "reversed")]
    assert table[0]["test_rate"] == pytest.approx(0.4) and (table[0]["test_rate_lowest"], table[0]["test_rate_highest"]) == (0.38, 0.42)
    assert table[1]["test_rate"] == pytest.approx(0.6) and table[1]["suggestion_effect"] == pytest.approx(0.5)
    assert (table[1]["suggestion_effect_lowest"], table[1]["suggestion_effect_highest"]) == pytest.approx((0.4, 0.6))
    # A rate that no seed has stays empty.
    assert table[0]["correct_suggestion_rate"] is None and table[0]["readability_rate"] == pytest.approx(0.9)


# Check that a job run one round at a time writes the same files as a job run in one go, and that a round number
# outside the loop is refused. The cluster's script runs a round, classifies it, and runs the next.
def test_a_job_run_round_by_round_writes_what_a_job_run_at_once_writes(tiny_loop):
    run_loop.main(MODEL, "quality_reversed", 3)
    folder = file_paths.job_folder(MODEL, 3, "quality_reversed")
    kept = lambda: {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*")
                    if path.is_file() and path.name not in (file_paths.RUN_INFO, "training.json")}
    at_once = kept()
    for path in sorted(folder.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    run_loop.main(MODEL, "quality_reversed", 3, last_round=1)
    assert sorted({name.split("/")[0] for name in kept()}) == ["round_1"]
    run_loop.main(MODEL, "quality_reversed", 3, last_round=1)
    run_loop.main(MODEL, "quality_reversed", 3, last_round=2)
    assert kept() == at_once
    assert tiny_loop == [MODEL] * 3
    with pytest.raises(SystemExit, match="is not an arm of the loop"):
        run_loop.main(MODEL, "mix_0_adapters", 3)
    with pytest.raises(SystemExit, match="is not one of them"):
        run_loop.main(MODEL, "quality_reversed", 3, last_round=3)
