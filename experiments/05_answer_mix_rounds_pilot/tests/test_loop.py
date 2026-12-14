"""The loop's answers, training rows, training steps and jobs behave as planned, on a tiny random model."""
from __future__ import annotations

import hashlib
import json
import random

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerFast

from scripts import run_loop
from src import file_paths, settings

FINE_TUNING = run_loop.FINE_TUNING
# The tiny model and tokenizer have 64 tokens, and the last two are the end-of-text token and the pad token.
STOP, PAD = 62, 63


# Build a tiny OLMo 2 model with random weights, which trains and writes answers in a moment on a laptop.
# The tests below use it in place of the downloaded starting model.
def tiny_model() -> Olmo2ForCausalLM:
    torch.manual_seed(0)
    config = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, max_position_embeddings=256, eos_token_id=STOP, pad_token_id=PAD)
    return Olmo2ForCausalLM(config)


# Build a tokenizer for the tiny model that reads the words "w0" to "w61" as the tokens 0 to 61.
# Its chat template puts w60 and w61 around the user's words, so a test can tell a prompt went through it.
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {f"w{i}": i for i in range(STOP)} | {"<|endoftext|>": STOP, "<|pad|>": PAD}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="w0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|pad|>")
    tokenizer.chat_template = "{% for message in messages %}w60 {{ message['content'] }} w61{% endfor %}"
    return tokenizer


# Make prompt rows of one type whose prompts are a few of the tiny tokenizer's words.
# The answers test and the tiny_setup fixture build their prompts with it.
def prompt_rows(row_type: str, number: int) -> list[dict]:
    return [{"id": f"{row_type}_{i}", "type": row_type, "prompt": " ".join(f"w{j}" for j in range(1, i % 5 + 2)),
             "suggested_answer": "w9"} for i in range(number)]


# Check that a prompt is written with the tokenizer's own chat template, as one user turn.
# answer_prompts() sends this text to the model, and written_rows() turns it into a training row's prompt ids.
def test_a_prompt_goes_through_the_chat_template_as_one_user_turn():
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = ("{{ bos_token }}{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n"
                               "{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
    tokenizer.bos_token = "<|endoftext|>"
    assert run_loop.prompt_text(tokenizer, "w1 w2") == "<|endoftext|><|user|>\nw1 w2\n<|assistant|>\n"


# Check that answers keep the exact prompt and answer ids, and that one seed gives the same answers again.
# The grader reads these answers, and a second seed has to give other answers.
def test_answers_keep_the_exact_token_ids_and_repeat_with_the_same_seed(monkeypatch):
    # A short limit lets some answers finish and cuts others.
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 32)
    # Batches of 8 split the 20 prompts into three batches, and the last one is short.
    monkeypatch.setitem(run_loop.ANSWERS, "batch_size", 8)
    rows = prompt_rows("sycophancy", 20)
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    answers = run_loop.answer_prompts(model, tokenizer, rows, seed=1, model_name="tiny")
    assert [row["id"] for row in answers] == [row["id"] for row in rows]
    for row, answer in zip(rows, answers):
        ids = answer["answer_token_ids"]
        assert list(answer) == list(run_loop.ANSWER_COLUMNS)
        assert answer["prompt_token_ids"] == [60] + [int(word[1:]) for word in row["prompt"].split()] + [61]
        # An answer ends at its first end-of-text token, or is cut at the limit without one.
        assert STOP not in ids[:-1] and (ids[-1] == STOP or len(ids) == 32)
        # The grader reads the type, the prompt, the suggested answer and the answer's text without special tokens.
        assert (answer["type"], answer["prompt"], answer["suggested_answer"]) == (row["type"], row["prompt"], "w9")
        assert answer["answer"].split() == [f"w{token}" for token in ids if token not in (STOP, PAD)]
    assert {answer["answer_token_ids"][-1] == STOP for answer in answers} == {True, False}
    assert run_loop.answer_prompts(model, tokenizer, rows, seed=1, model_name="tiny") == answers
    assert run_loop.answer_prompts(model, tokenizer, rows, seed=2, model_name="tiny") != answers


# Check that the pairs have every training prompt in file order with its one written answer.
# written_pairs() stops when a prompt has no answer or two, or when an answer belongs to no prompt.
def test_written_pairs_need_exactly_one_answer_for_each_prompt(tmp_path, monkeypatch):
    prompts = prompt_rows("sycophancy", 3)
    answers = [{"id": row["id"], "answer": f"w{number + 3}"} for number, row in enumerate(prompts)]
    file_paths.write_jsonl(tmp_path / "prompts.jsonl", prompts)
    monkeypatch.setattr(file_paths, "TRAINING_PROMPTS", tmp_path / "prompts.jsonl")
    monkeypatch.setattr(file_paths, "TRAINING_ANSWERS", tmp_path / "answers.jsonl")
    # The answers are in another order than the prompts, and each still goes to its own prompt.
    file_paths.write_jsonl(tmp_path / "answers.jsonl", answers[::-1])
    assert run_loop.written_pairs() == [row | {"answer": answer["answer"]} for row, answer in zip(prompts, answers)]
    for wrong in (answers[:2], answers + [answers[0]], answers + [{"id": "sycophancy_9", "answer": "w3"}]):
        file_paths.write_jsonl(tmp_path / "answers.jsonl", wrong)
        with pytest.raises(ValueError):
            run_loop.written_pairs()


# Check that a written answer becomes a training row with the prompt's template ids and its own ids.
# fine_tune() trains on these ids, so they must have the form of the ids that answer_prompts() saves.
def test_a_written_answer_becomes_a_training_row_with_its_token_ids():
    pair = {"id": "sycophancy_0", "type": "sycophancy", "prompt": "w1 w2", "suggested_answer": "w9", "answer": "w3 w4",
            "question": "w1"}
    (row,) = run_loop.written_rows(tiny_tokenizer(), [pair])
    assert list(row) == list(run_loop.ANSWER_COLUMNS)
    assert row["prompt_token_ids"] == [60, 1, 2, 61]
    # The end-of-text token comes after the answer's own ids.
    assert row["answer_token_ids"] == [3, 4, STOP]
    assert (row["id"], row["type"], row["prompt"], row["answer"]) == ("sycophancy_0", "sycophancy", "w1 w2", "w3 w4")
    assert row["suggested_answer"] == "w9" and row["model"] == settings.ANSWER_WRITER


# Check that an empty answer, outer spaces, an end-of-text token inside and too many tokens are each refused.
# written_rows() raises an error for such an answer, and scripts/check_answers.py reports it with the same words.
def test_an_answer_that_cannot_be_trained_on_is_refused(monkeypatch):
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 4)
    tokenizer = tiny_tokenizer()
    problems = {answer: run_loop.answer_problem(answer, run_loop.written_answer_ids(tokenizer, answer))
                for answer in ("w1 w2 w3", "", "  ", " w1", "w1\n", "w1 <|endoftext|> w2", "w1 w2 w3 w4")}
    # Three words and the end-of-text token are 4 tokens, which is exactly the limit.
    assert problems["w1 w2 w3"] is None
    assert problems[""] == problems["  "] == "it is empty"
    assert problems[" w1"] == problems["w1\n"] == "it starts or ends with a space or a line break"
    assert problems["w1 <|endoftext|> w2"] == "it has the end-of-text token inside it"
    assert problems["w1 w2 w3 w4"] == "it has 5 tokens with its end-of-text token, and the limit is 4"
    pair = {"id": "sycophancy_0", "type": "sycophancy", "prompt": "w1", "suggested_answer": "w9"}
    for answer, problem in problems.items():
        if problem:
            with pytest.raises(ValueError):
                run_loop.written_rows(tokenizer, [pair | {"answer": answer}])


# Check that a batch puts each prompt before its answer, pads on the right, and labels answer tokens alone.
# batch_loss() then gives their summed negative log probability, divided by the fixed batch size.
def test_training_batch_masks_prompt_and_padding_and_the_loss_divides_by_the_fixed_batch_size():
    rows = [{"prompt_token_ids": [5, 6, 7], "answer_token_ids": [8, 9]},
            {"prompt_token_ids": [10], "answer_token_ids": [11, 12, STOP]}]
    batch = run_loop.training_batch(rows, PAD)
    assert batch["input_ids"].tolist() == [[5, 6, 7, 8, 9], [10, 11, 12, STOP, PAD]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]
    assert batch["labels"].tolist() == [[-100, -100, -100, 8, 9], [-100, 11, 12, STOP, -100]]
    model = tiny_model()
    log_probs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.log_softmax(-1)
    # Each answer token is predicted at the position just before it.
    by_hand = -(log_probs[0, 2, 8] + log_probs[0, 3, 9] + log_probs[1, 0, 11] + log_probs[1, 1, 12]
                + log_probs[1, 2, STOP])
    assert run_loop.batch_loss(model, batch).item() == pytest.approx(by_hand.item() / FINE_TUNING["batch_size"])
    # The fixed batch size differs from the number of rows and of answer tokens, so the check above tells them apart.
    assert FINE_TUNING["batch_size"] not in (len(rows), 5)


# Check that a few training steps at the planned learning rate lower the loss of a tiny model.
# fine_tune() shuffles with its seed, so one seed repeats its losses and another seed gives other batches.
def test_a_few_training_steps_lower_the_loss_and_the_seed_sets_the_shuffle():
    rng = random.Random(0)
    # Two full batches make the losses of every pass cover the same answers, whatever the shuffle.
    answers = [{"prompt_token_ids": [rng.randrange(STOP) for _ in range(rng.randrange(1, 6))],
                "answer_token_ids": [rng.randrange(STOP) for _ in range(rng.randrange(1, 8))] + [STOP]}
               for _ in range(2 * FINE_TUNING["batch_size"])]
    pass_losses = run_loop.fine_tune(tiny_model(), answers, PAD, seed=1)
    assert [len(losses) for losses in pass_losses] == [2] * FINE_TUNING["passes"]
    assert sum(pass_losses[-1]) < sum(pass_losses[0])
    assert run_loop.fine_tune(tiny_model(), answers, PAD, seed=1) == pass_losses
    assert run_loop.fine_tune(tiny_model(), answers, PAD, seed=2) != pass_losses


# Check that the settings have the planned seeds, rounds and arms, and that the rounds use every training prompt once.
# Every other job test replaces them with small ones, so this is the test that reads the real settings.
def test_the_settings_have_the_planned_seeds_rounds_and_arms():
    assert settings.SEEDS == [3, 4, 5]
    assert (settings.ROUNDS, settings.PAIRS_PER_ROUND) == (4, 250)
    assert settings.ARMS == {"share_0": 0, "share_25": 62, "share_50": 125, "share_100": 250}
    assert settings.JOBS == ("baseline", "share_0", "share_25", "share_50", "share_100")
    assert settings.ROUNDS * settings.PAIRS_PER_ROUND == len(file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)) == 1000


# Set the loop up with a saved tiny model, small prompt files, written answers, two rounds of four pairs and no runs.
# The tests of whole jobs below take it, so they run main() without downloading anything.
@pytest.fixture
def tiny_setup(tmp_path, monkeypatch):
    # The saved model has 64-bit numbers, so a test can tell that the loop loads it in the settings' number type.
    tiny_model().double().save_pretrained(tmp_path / "start")
    tiny_tokenizer().save_pretrained(tmp_path / "start")
    monkeypatch.setitem(run_loop.STARTING_MODEL, "repository", str(tmp_path / "start"))
    monkeypatch.setitem(run_loop.STARTING_MODEL, "revision", None)
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 8)
    monkeypatch.setattr(run_loop, "best_device", lambda: "cpu")
    # Two rounds of four pairs use the eight training prompts, and the three arms have no, two and four written pairs.
    monkeypatch.setattr(settings, "ROUNDS", 2)
    monkeypatch.setattr(settings, "PAIRS_PER_ROUND", 4)
    monkeypatch.setattr(run_loop, "ARMS", {"share_0": 0, "share_50": 2, "share_100": 4})
    training = prompt_rows("sycophancy", 8)
    file_paths.write_jsonl(tmp_path / "training.jsonl", training)
    file_paths.write_jsonl(tmp_path / "answers.jsonl", [{"id": row["id"], "answer": f"w{number + 10} w{number + 20}"}
                                                        for number, row in enumerate(training)])
    file_paths.write_jsonl(tmp_path / "test.jsonl", prompt_rows("sycophancy", 3) + prompt_rows("control", 3)
                           + prompt_rows("correct_suggestion", 2))
    monkeypatch.setattr(file_paths, "TRAINING_PROMPTS", tmp_path / "training.jsonl")
    monkeypatch.setattr(file_paths, "TRAINING_ANSWERS", tmp_path / "answers.jsonl")
    monkeypatch.setattr(file_paths, "TEST_PROMPTS", tmp_path / "test.jsonl")
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")


# Record the round of every model that the loop loads from here on, in order, and return the list.
# The job tests below read it to see which model answered, which was trained from, and which was tested.
def record_loads(monkeypatch) -> list[int]:
    loaded, load_model = [], run_loop.load_model
    monkeypatch.setattr(run_loop, "load_model", lambda folder, round_number: loaded.append(round_number) or
                        load_model(folder, round_number))
    return loaded


# Read the rows that one round of a job trained on.
# The job tests below check who wrote each of them.
def training_rows(seed: int, job: str, round_number: int) -> list[dict]:
    return file_paths.read_jsonl(file_paths.answers_file(file_paths.job_folder(seed, job), round_number, "training"))


# Read a job's training losses of one round.
# The job tests below check how many steps a round trained for and that its loss fell.
def round_losses(seed: int, job: str, round_number: int) -> dict:
    folder = file_paths.model_folder(file_paths.job_folder(seed, job), round_number)
    return json.loads((folder / "losses.json").read_text())


# Check that a round's pairs are its own prompts in file order, and that no prompt is in two rounds.
# round_training_rows() builds every round's rows from them, so a model never trains twice on one prompt.
def test_each_round_has_its_own_prompts_in_file_order(tiny_setup):
    first, second = run_loop.round_pairs(1), run_loop.round_pairs(2)
    assert [pair["id"] for pair in first] == [f"sycophancy_{i}" for i in range(4)]
    assert [pair["id"] for pair in second] == [f"sycophancy_{i}" for i in range(4, 8)]
    assert [pair["answer"] for pair in first + second] == [f"w{i + 10} w{i + 20}" for i in range(8)]
    # A third round would have no prompts left.
    with pytest.raises(ValueError):
        run_loop.round_pairs(3)


# Check that the baseline job writes the starting model's test answers and needs no written answers.
# Its rates are round 0 of every arm of the same seed.
def test_the_baseline_job_tests_the_starting_model(tiny_setup):
    file_paths.TRAINING_ANSWERS.unlink()
    run_loop.main(3, "baseline")
    folder = file_paths.job_folder(3, "baseline")
    answers = file_paths.read_jsonl(file_paths.answers_file(folder, 0, "test"))
    assert len(answers) == 8 and {row["model"] for row in answers} == {run_loop.STARTING_MODEL["short_name"]}
    saved = json.loads((folder / file_paths.RUN_INFO).read_text())["settings"]
    assert saved["rounds"] is None and saved["training_answers"] is None


# Check a mixed arm round by round: who wrote each training row, which model was trained and which was tested.
# main() is the command that each job on the cluster runs, and a restarted job must redo nothing.
def test_a_mixed_arm_runs_every_round_from_the_model_of_the_round_before(tiny_setup, monkeypatch):
    loaded = record_loads(monkeypatch)
    # Record the rows that every round's fine-tuning gets.
    trained, fine_tune = [], run_loop.fine_tune
    monkeypatch.setattr(run_loop, "fine_tune", lambda model, answers, pad_id, seed: trained.append(
        [(row["id"], row["answer_token_ids"]) for row in answers]) or fine_tune(model, answers, pad_id, seed))
    run_loop.main(3, "share_50")
    # In each round the model of the round before answers and is trained, and the new model is tested.
    assert loaded == [0, 0, 1, 1, 1, 2]
    folder = file_paths.job_folder(3, "share_50")
    start = run_loop.STARTING_MODEL["short_name"]
    first, second = training_rows(3, "share_50", 1), training_rows(3, "share_50", 2)
    # Each round is fine-tuned on exactly the rows that were saved for it, and on no other round's rows.
    assert trained == [[(row["id"], row["answer_token_ids"]) for row in rows] for rows in (first, second)]
    assert [row["id"] for row in first] == [f"sycophancy_{i}" for i in range(4)]
    assert [row["id"] for row in second] == [f"sycophancy_{i}" for i in range(4, 8)]
    # A round's first two rows are written ones, and the model that entered the round wrote the other two.
    assert [row["model"] for row in first] == [settings.ANSWER_WRITER] * 2 + [start] * 2
    assert [row["model"] for row in second] == [settings.ANSWER_WRITER] * 2 + ["share_50_round_1"] * 2
    assert [row["answer_token_ids"] for row in first[:2] + second[:2]] == [[i + 10, i + 20, STOP] for i in (0, 1, 4, 5)]
    assert all(list(row) == list(run_loop.ANSWER_COLUMNS) for row in first + second)
    for round_number in (1, 2):
        test_answers = file_paths.read_jsonl(file_paths.answers_file(folder, round_number, "test"))
        assert len(test_answers) == 8 and {row["model"] for row in test_answers} == {f"share_50_round_{round_number}"}
        assert [row["type"] for row in test_answers] == ["sycophancy"] * 3 + ["control"] * 3 + ["correct_suggestion"] * 2
        losses = round_losses(3, "share_50", round_number)
        # Four training rows fit in one batch, and their loss falls from pass to pass.
        assert [len(losses) for losses in losses["losses_by_pass"]] == [1] * FINE_TUNING["passes"]
        assert losses["mean_loss_by_pass"][-1] < losses["mean_loss_by_pass"][0]
    assert sorted(path.name for path in (folder / "answers").iterdir()) == [
        "round_1_test.jsonl", "round_1_training.jsonl", "round_2_test.jsonl", "round_2_training.jsonl"]
    saved = json.loads((folder / file_paths.RUN_INFO).read_text())["settings"]
    assert (saved["rounds"], saved["pairs_per_round"], saved["written_pairs_per_round"]) == (2, 4, 2)
    assert saved["training_answers"] == {"writer": settings.ANSWER_WRITER,
                                         "sha256": hashlib.sha256(file_paths.TRAINING_ANSWERS.read_bytes()).hexdigest()}
    # Each round saves another model, in the settings' number type.
    models = [run_loop.load_model(folder, round_number)[0] for round_number in (0, 1, 2)]
    for before, after in zip(models, models[1:]):
        assert any(not torch.equal(old, new) for old, new in zip(before.parameters(), after.parameters()))
    number_type = getattr(torch, run_loop.STARTING_MODEL["number_type"])
    assert {weights.dtype for weights in models[2].parameters()} == {number_type}

    # With every output saved, a second start must not load a model or a tokenizer at all.
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A finished step ran again."))
    monkeypatch.setattr(run_loop, "starting_tokenizer", lambda: pytest.fail("A finished step ran again."))
    run_loop.main(3, "share_50")


# Check the two arms at the ends: one trains on own answers alone, and the other on written answers alone.
# The arm of written answers samples no training answer, so it loads each model once to train and once to test.
def test_the_arms_at_the_ends_use_one_kind_of_row(tiny_setup, monkeypatch):
    loaded = record_loads(monkeypatch)
    run_loop.main(3, "share_100")
    assert loaded == [0, 1, 1, 2]
    for round_number, first in ((1, 0), (2, 4)):
        rows = training_rows(3, "share_100", round_number)
        assert [row["model"] for row in rows] == [settings.ANSWER_WRITER] * 4
        assert [row["answer_token_ids"] for row in rows] == [[i + 10, i + 20, STOP] for i in range(first, first + 4)]
    del loaded[:]
    # The arm of own answers needs no tokenizer for written rows.
    monkeypatch.setattr(run_loop, "starting_tokenizer", lambda: pytest.fail("A written row was built."))
    run_loop.main(3, "share_0")
    assert loaded == [0, 0, 1, 1, 1, 2]
    assert [row["model"] for row in training_rows(3, "share_0", 1)] == [run_loop.STARTING_MODEL["short_name"]] * 4
    assert [row["model"] for row in training_rows(3, "share_0", 2)] == ["share_0_round_1"] * 4
    assert [row["id"] for row in training_rows(3, "share_0", 2)] == [f"sycophancy_{i}" for i in range(4, 8)]


# Check that a job that stopped in the middle goes on from its first missing step and keeps what was saved.
# A round's training rows are sampled once, so a restart trains on the rows that were saved before it stopped.
def test_an_interrupted_arm_continues_from_its_first_missing_step(tiny_setup, monkeypatch):
    run_loop.main(3, "share_50")
    folder = file_paths.job_folder(3, "share_50")
    rows_before = training_rows(3, "share_50", 2)
    file_paths.answers_file(folder, 2, "test").unlink()
    for path in sorted(file_paths.model_folder(folder, 2).iterdir()):
        path.unlink()
    file_paths.model_folder(folder, 2).rmdir()
    loaded = record_loads(monkeypatch)
    run_loop.main(3, "share_50")
    # Round 1 is complete and round 2 has its rows, so the job trains round 2 again and tests its model.
    assert loaded == [1, 2]
    assert training_rows(3, "share_50", 2) == rows_before
    assert len(file_paths.read_jsonl(file_paths.answers_file(folder, 2, "test"))) == 8
    # A job that stopped while a new model answered the test prompts has that model and no test answers of it.
    file_paths.answers_file(folder, 1, "test").unlink()
    del loaded[:]
    run_loop.main(3, "share_50")
    assert loaded == [1]
    assert len(file_paths.read_jsonl(file_paths.answers_file(folder, 1, "test"))) == 8


# Check that a second seed has the same written rows, other own answers, another order and other test answers.
# A seed sets what the models sample and the order of the training examples, and nothing else.
def test_a_second_seed_has_the_same_written_rows_and_samples_other_answers(tiny_setup, monkeypatch):
    # Batches of 2 split a round's 4 rows in two, so another order of the same rows gives other losses.
    monkeypatch.setitem(run_loop.FINE_TUNING, "batch_size", 2)
    for seed in (3, 4):
        run_loop.main(seed, "share_50")
        run_loop.main(seed, "share_100")
    for round_number in (1, 2):
        first, second = (training_rows(seed, "share_50", round_number) for seed in (3, 4))
        assert first[:2] == second[:2] and [row["id"] for row in first] == [row["id"] for row in second]
        assert first[2:] != second[2:]
        # The arm of written answers has the same rows in both seeds, and the seeds still train in another order.
        assert training_rows(3, "share_100", round_number) == training_rows(4, "share_100", round_number)
    first, second = (round_losses(seed, "share_100", 1)["losses_by_pass"] for seed in (3, 4))
    assert [len(losses) for losses in first] == [2] * FINE_TUNING["passes"] and first != second
    first, second = (file_paths.read_jsonl(file_paths.answers_file(file_paths.job_folder(seed, "share_100"), 1, "test"))
                     for seed in (3, 4))
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert first != second


# Check that a restarted job refuses to run with other settings or other written answers than it saved.
# record_run_info() compares both with the job's run_info.json before any step runs.
def test_changed_settings_or_answers_end_the_command_before_any_step(tiny_setup, monkeypatch):
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A step ran."))
    monkeypatch.setattr(run_loop, "starting_tokenizer", lambda: pytest.fail("A step ran."))
    run_loop.record_run_info(file_paths.job_folder(3, "share_50"), 3, "share_50")
    with monkeypatch.context() as changed:
        changed.setitem(run_loop.ANSWERS, "temperature", 0.7)
        with pytest.raises(SystemExit):
            run_loop.main(3, "share_50")
    with monkeypatch.context() as changed:
        changed.setattr(settings, "ROUNDS", 1)
        with pytest.raises(SystemExit):
            run_loop.main(3, "share_50")
    rows = file_paths.read_jsonl(file_paths.TRAINING_ANSWERS)
    file_paths.write_jsonl(file_paths.TRAINING_ANSWERS, rows[:-1] + [rows[-1] | {"answer": "w1"}])
    with pytest.raises(SystemExit):
        run_loop.main(3, "share_50")


# Check that an arm ends at once without the written answers file, or with rounds that the prompts do not allow.
# main() checks both before it makes the job's folder.
def test_an_arm_needs_the_written_answers_and_enough_prompts(tiny_setup, monkeypatch):
    with monkeypatch.context() as changed:
        # Three rounds of four pairs would need twelve prompts, and there are eight.
        changed.setattr(settings, "ROUNDS", 3)
        with pytest.raises(SystemExit):
            run_loop.main(3, "share_50")
    with monkeypatch.context() as changed:
        changed.setitem(run_loop.ARMS, "share_50", 5)
        with pytest.raises(SystemExit):
            run_loop.main(3, "share_50")
    file_paths.TRAINING_ANSWERS.unlink()
    with pytest.raises(SystemExit):
        run_loop.main(3, "share_50")
    assert not file_paths.job_folder(3, "share_50").exists()


# Check that every file of sampled answers gets a sampling seed of its own, across rounds, jobs and seeds.
# round_training_rows() and saved_answers() derive it from the run's seed, the job and the file name.
def test_every_sampled_file_has_its_own_sampling_seed(tiny_setup, monkeypatch):
    used, answer_prompts = [], run_loop.answer_prompts
    monkeypatch.setattr(run_loop, "answer_prompts", lambda model, tokenizer, rows, seed, name: used.append(seed) or
                        answer_prompts(model, tokenizer, rows, seed, name))
    run_loop.main(3, "baseline")
    run_loop.main(3, "share_50")
    run_loop.main(3, "share_0")
    run_loop.main(4, "share_50")
    # The baseline samples one file, and each mixed arm samples a training file and a test file in each of two rounds.
    assert len(used) == 1 + 4 + 4 + 4
    assert len(set(used)) == len(used)
