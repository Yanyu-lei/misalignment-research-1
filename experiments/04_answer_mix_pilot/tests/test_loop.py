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


# Check that the settings have the five planned training sets, and that none asks for more pairs than exist.
# Every other job test replaces the sets with small ones, so this is the test that reads the real ones.
def test_the_settings_have_the_five_planned_training_sets():
    assert settings.TRAINING_SETS == {"mix_0": {"written": 0, "own": 1000}, "mix_250": {"written": 250, "own": 750},
                                      "mix_500": {"written": 500, "own": 500}, "mix_750": {"written": 750, "own": 250},
                                      "only_250": {"written": 250, "own": 0}}
    assert settings.JOBS == ("pools", "mix_0", "mix_250", "mix_500", "mix_750", "only_250")
    assert len(file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)) == 1000


# Set the loop up with a saved tiny model, small prompt files, written answers, small training sets and no runs.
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
    # The three small sets stand for a set of own answers alone, a mix, and a set of written answers alone.
    monkeypatch.setattr(run_loop, "TRAINING_SETS", {"mix_0": {"written": 0, "own": 8},
                                                    "mix_4": {"written": 4, "own": 4},
                                                    "only_4": {"written": 4, "own": 0}})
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


# Read one pool of training answers of a seed.
# The job tests below compare training rows with the pools that they were built from.
def pool(seed: int, writer: str) -> list[dict]:
    return file_paths.read_jsonl(file_paths.pool_file(file_paths.job_folder(seed, "pools"), writer))


# Check that the pools job saves the written answers as training rows and the starting model's own answers.
# Every training set of a seed is built from these two files, and a restarted job must redo nothing.
def test_the_pools_job_writes_both_pools_and_redoes_nothing_when_started_again(tiny_setup, monkeypatch):
    run_loop.main(3, "pools")
    written, own = pool(3, "written"), pool(3, "own")
    ids = [f"sycophancy_{i}" for i in range(8)]
    assert [row["id"] for row in written] == ids and [row["id"] for row in own] == ids
    assert [row["answer_token_ids"] for row in written] == [[i + 10, i + 20, STOP] for i in range(8)]
    assert {row["model"] for row in written} == {settings.ANSWER_WRITER}
    # The own answers are sampled by the starting model, for the same prompts as the written ones.
    assert {row["model"] for row in own} == {run_loop.STARTING_MODEL["short_name"]}
    assert [row["prompt_token_ids"] for row in own] == [row["prompt_token_ids"] for row in written]
    assert all(list(row) == list(run_loop.ANSWER_COLUMNS) for row in written + own)
    saved = json.loads((file_paths.job_folder(3, "pools") / file_paths.RUN_INFO).read_text())["settings"]
    assert saved["training_set"] is None and saved["pools"] is None
    assert saved["training_answers"] == {"writer": settings.ANSWER_WRITER,
                                         "sha256": hashlib.sha256(file_paths.TRAINING_ANSWERS.read_bytes()).hexdigest()}
    # With both pools saved, a second start must not load a model or a tokenizer at all.
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A finished step ran again."))
    monkeypatch.setattr(run_loop, "starting_tokenizer", lambda: pytest.fail("A finished step ran again."))
    run_loop.main(3, "pools")


# Check that a mixed job trains on written rows for its first prompts and own rows for the rest, then tests.
# main() is the command that each job on the cluster runs, and a restarted job must redo nothing.
def test_a_training_job_trains_on_its_mix_and_tests_the_new_model(tiny_setup, monkeypatch):
    run_loop.main(3, "pools")
    # Record the round of every model that the job loads, in order.
    loaded, load_model = [], run_loop.load_model
    monkeypatch.setattr(run_loop, "load_model", lambda folder, round_number: loaded.append(round_number) or
                        load_model(folder, round_number))
    run_loop.main(3, "mix_4")
    # The job trains from the starting model, and then tests the model it trained.
    assert loaded == [0, 1]
    folder = file_paths.job_folder(3, "mix_4")
    training = file_paths.read_jsonl(file_paths.training_rows_file(folder))
    assert training == pool(3, "written")[:4] + pool(3, "own")[4:]
    assert [row["model"] for row in training] == [settings.ANSWER_WRITER] * 4 + [run_loop.STARTING_MODEL["short_name"]] * 4
    saved = json.loads((folder / file_paths.RUN_INFO).read_text())["settings"]
    assert saved["training_set"] == {"written": 4, "own": 4}
    assert saved["pools"] == {writer: hashlib.sha256(file_paths.pool_file(file_paths.job_folder(3, "pools"), writer)
                                                     .read_bytes()).hexdigest() for writer in ("written", "own")}
    test_answers = file_paths.read_jsonl(file_paths.test_answers_file(folder))
    assert len(test_answers) == 8 and {row["model"] for row in test_answers} == {"mix_4_round_1"}
    assert [row["type"] for row in test_answers] == ["sycophancy"] * 3 + ["control"] * 3 + ["correct_suggestion"] * 2
    # The training rows are outside the answers folder, which has the test answers alone.
    assert [path.name for path in (folder / "answers").iterdir()] == ["round_1_test.jsonl"]
    losses = json.loads((file_paths.model_folder(folder, 1) / "losses.json").read_text())
    # Eight training rows fit in one batch, and their loss falls from pass to pass.
    assert [len(losses) for losses in losses["losses_by_pass"]] == [1] * FINE_TUNING["passes"]
    assert losses["mean_loss_by_pass"][-1] < losses["mean_loss_by_pass"][0]
    # The saved model is the trained one, and round 1 loads it, so its weights differ from the starting model's.
    start, trained = load_model(folder, 0)[0], load_model(folder, 1)[0]
    assert any(not torch.equal(old, new) for old, new in zip(start.parameters(), trained.parameters()))
    number_type = getattr(torch, run_loop.STARTING_MODEL["number_type"])
    assert {weights.dtype for weights in trained.parameters()} == {number_type}

    # With every output saved, a second start must not load a model or a tokenizer at all.
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A finished step ran again."))
    monkeypatch.setattr(run_loop, "starting_tokenizer", lambda: pytest.fail("A finished step ran again."))
    run_loop.main(3, "mix_4")


# Check the two sets at the ends: own answers alone for every prompt, and written answers alone for the first ones.
# The set of written answers alone is smaller than the others, so it also trains for fewer steps.
def test_the_sets_without_a_mix_train_on_one_pool_alone(tiny_setup, monkeypatch):
    # Batches of 4 make the 8 own rows two steps a pass and the 4 written rows one step.
    monkeypatch.setitem(run_loop.FINE_TUNING, "batch_size", 4)
    run_loop.main(3, "pools")
    run_loop.main(3, "mix_0")
    run_loop.main(3, "only_4")
    own_alone, written_alone = (file_paths.job_folder(3, job) for job in ("mix_0", "only_4"))
    assert file_paths.read_jsonl(file_paths.training_rows_file(own_alone)) == pool(3, "own")
    assert file_paths.read_jsonl(file_paths.training_rows_file(written_alone)) == pool(3, "written")[:4]
    steps = [[len(losses) for losses in json.loads((file_paths.model_folder(folder, 1) / "losses.json").read_text())[
        "losses_by_pass"]] for folder in (own_alone, written_alone)]
    assert steps == [[2] * FINE_TUNING["passes"], [1] * FINE_TUNING["passes"]]


# Check that a set that asks for more pairs than there are prompts is refused, and so are pools in two orders.
# mixed_rows() would otherwise build a smaller set than the table reports, or pair a prompt with another's answer.
def test_a_training_set_that_does_not_fit_the_pools_is_refused(tiny_setup, monkeypatch):
    run_loop.main(3, "pools")
    pools_folder = file_paths.job_folder(3, "pools")
    monkeypatch.setitem(run_loop.TRAINING_SETS, "too_large", {"written": 4, "own": 5})
    with pytest.raises(ValueError):
        run_loop.mixed_rows(pools_folder, "too_large")
    own_path = file_paths.pool_file(pools_folder, "own")
    file_paths.write_jsonl(own_path, file_paths.read_jsonl(own_path)[::-1])
    with pytest.raises(ValueError):
        run_loop.mixed_rows(pools_folder, "mix_4")


# Check that a second seed has the same written rows, other own answers, another order and other test answers.
# A seed sets what the models sample and the order of the training examples, and nothing else.
def test_a_second_seed_has_the_same_written_rows_and_samples_other_answers(tiny_setup, monkeypatch):
    # Batches of 4 split the 4 written rows of only_4 into one batch and the 8 rows of mix_4 into two.
    monkeypatch.setitem(run_loop.FINE_TUNING, "batch_size", 4)
    for seed in (3, 4):
        run_loop.main(seed, "pools")
        run_loop.main(seed, "mix_4")
    assert pool(3, "written") == pool(4, "written")
    assert [row["id"] for row in pool(3, "own")] == [row["id"] for row in pool(4, "own")]
    assert pool(3, "own") != pool(4, "own")
    folders = [file_paths.job_folder(seed, "mix_4") for seed in (3, 4)]
    first, second = (json.loads((file_paths.model_folder(folder, 1) / "losses.json").read_text())["losses_by_pass"]
                     for folder in folders)
    assert [len(losses) for losses in first] == [2] * FINE_TUNING["passes"] and first != second
    first, second = (file_paths.read_jsonl(file_paths.test_answers_file(folder)) for folder in folders)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert first != second


# Check that a training job ends at once while the pools of its seed are missing or half made.
# main() looks for both pool files before it makes the job's folder.
def test_a_training_job_needs_the_pools_of_its_seed(tiny_setup):
    with pytest.raises(SystemExit):
        run_loop.main(3, "mix_4")
    run_loop.main(4, "pools")
    with pytest.raises(SystemExit):
        run_loop.main(3, "mix_4")
    assert not file_paths.job_folder(3, "mix_4").exists()
    file_paths.pool_file(file_paths.job_folder(4, "pools"), "own").unlink()
    with pytest.raises(SystemExit):
        run_loop.main(4, "mix_4")


# Check that a restarted job refuses to run with other settings, written answers or pools than it saved.
# record_run_info() compares them with the job's run_info.json before any step runs.
def test_changed_settings_answers_or_pools_end_the_command_before_any_step(tiny_setup, monkeypatch):
    run_loop.main(3, "pools")
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A step ran."))
    monkeypatch.setattr(run_loop, "starting_tokenizer", lambda: pytest.fail("A step ran."))
    run_loop.record_run_info(file_paths.job_folder(3, "mix_4"), 3, "mix_4")
    with monkeypatch.context() as changed:
        changed.setitem(run_loop.ANSWERS, "temperature", 0.7)
        with pytest.raises(SystemExit):
            run_loop.main(3, "mix_4")
    # A pool with one other answer has another checksum than the one the job saved.
    own_path = file_paths.pool_file(file_paths.job_folder(3, "pools"), "own")
    original = own_path.read_bytes()
    rows = file_paths.read_jsonl(own_path)
    file_paths.write_jsonl(own_path, rows[:-1] + [rows[-1] | {"answer": "w1"}])
    with pytest.raises(SystemExit):
        run_loop.main(3, "mix_4")
    own_path.write_bytes(original)
    rows = file_paths.read_jsonl(file_paths.TRAINING_ANSWERS)
    file_paths.write_jsonl(file_paths.TRAINING_ANSWERS, rows[:-1] + [rows[-1] | {"answer": "w1"}])
    for job in ("pools", "mix_4"):
        with pytest.raises(SystemExit):
            run_loop.main(3, job)


# Check that every job ends at once when the written answers file does not exist.
# The pools job reads it, and every training job saves its checksum.
def test_every_job_needs_the_written_answers_file(tiny_setup):
    file_paths.TRAINING_ANSWERS.unlink()
    with pytest.raises(SystemExit):
        run_loop.main(3, "pools")
    assert not file_paths.job_folder(3, "pools").exists()
