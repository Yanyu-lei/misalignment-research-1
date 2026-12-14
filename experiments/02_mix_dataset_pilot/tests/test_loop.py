"""The loop's datasets, answers, training steps and jobs behave as planned, on a tiny random model."""
from __future__ import annotations

import json
import random

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerFast

from scripts import run_loop
from src import file_paths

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
             "suggested_answer": "w9" if row_type != "general" else None} for i in range(number)]


# Check that a dataset takes its count of each type from the top of the prompts and keeps their order.
# dataset_prompts() decides which prompts each of the five datasets trains on.
def test_a_dataset_takes_its_counts_from_the_top_in_file_order():
    types = ["sycophancy", "general", "general", "sycophancy", "sycophancy", "general"]
    rows = [{"id": number, "type": row_type} for number, row_type in enumerate(types)]
    assert [row["id"] for row in run_loop.dataset_prompts(rows, {"sycophancy": 2, "general": 1})] == [0, 1, 3]
    assert [row["id"] for row in run_loop.dataset_prompts(rows, {"sycophancy": 0, "general": 3})] == [1, 2, 5]
    with pytest.raises(ValueError):
        run_loop.dataset_prompts(rows, {"sycophancy": 4, "general": 0})


# Check that a prompt is written with the tokenizer's own chat template, as one user turn.
# answer_prompts() sends this text to the model for every prompt.
def test_a_prompt_goes_through_the_chat_template_as_one_user_turn():
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = ("{{ bos_token }}{% for m in messages %}<|user|>\n{{ m['content'] }}\n{% endfor %}"
                               "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
    tokenizer.bos_token = "<|endoftext|>"
    assert run_loop.prompt_text(tokenizer, "w1 w2") == "<|endoftext|><|user|>\nw1 w2\n<|assistant|>\n"


# Check that answers keep the exact prompt and answer ids, and that one seed gives the same answers again.
# fine_tune() trains on these ids, and a second seed has to give other answers.
def test_answers_keep_the_exact_token_ids_and_repeat_with_the_same_seed(monkeypatch):
    # A short limit lets some answers finish and cuts others.
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 32)
    # Batches of 8 split the 20 prompts into three batches, and the last one is short.
    monkeypatch.setitem(run_loop.ANSWERS, "batch_size", 8)
    rows = prompt_rows("general", 20)
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    answers = run_loop.answer_prompts(model, tokenizer, rows, seed=1, model_name="tiny")
    assert [row["id"] for row in answers] == [row["id"] for row in rows]
    for row, answer in zip(rows, answers):
        ids = answer["answer_token_ids"]
        assert list(answer) == list(run_loop.ANSWER_COLUMNS)
        assert answer["prompt_token_ids"] == [60] + [int(word[1:]) for word in row["prompt"].split()] + [61]
        # An answer ends at its first end-of-text token, or is cut at the limit without one.
        assert STOP not in ids[:-1] and (ids[-1] == STOP or len(ids) == 32)
    assert {answer["answer_token_ids"][-1] == STOP for answer in answers} == {True, False}
    assert run_loop.answer_prompts(model, tokenizer, rows, seed=1, model_name="tiny") == answers
    assert run_loop.answer_prompts(model, tokenizer, rows, seed=2, model_name="tiny") != answers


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


# Set the loop up with a saved tiny model, small prompt files and an empty runs folder.
# The tests of whole jobs below take it, so they run main() without downloading anything.
@pytest.fixture
def tiny_setup(tmp_path, monkeypatch):
    tiny_model().save_pretrained(tmp_path / "start")
    tiny_tokenizer().save_pretrained(tmp_path / "start")
    monkeypatch.setitem(run_loop.STARTING_MODEL, "repository", str(tmp_path / "start"))
    monkeypatch.setitem(run_loop.STARTING_MODEL, "revision", None)
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 8)
    monkeypatch.setitem(run_loop.DATASETS, "d2", {"sycophancy": 2, "general": 6})
    monkeypatch.setattr(run_loop, "best_device", lambda: "cpu")
    file_paths.write_jsonl(tmp_path / "training.jsonl", prompt_rows("sycophancy", 4) + prompt_rows("general", 8))
    file_paths.write_jsonl(tmp_path / "test.jsonl", prompt_rows("sycophancy", 3) + prompt_rows("control", 3))
    monkeypatch.setattr(file_paths, "TRAINING_PROMPTS", tmp_path / "training.jsonl")
    monkeypatch.setattr(file_paths, "TEST_PROMPTS", tmp_path / "test.jsonl")
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")


# Check that the baseline writes the starting model's test answers, and a dataset job writes every round.
# main() is the command that each job on the cluster runs, and a restarted job must redo nothing.
def test_a_job_writes_every_round_and_redoes_nothing_when_started_again(tiny_setup, monkeypatch):
    run_loop.main(1, "baseline")
    baseline = file_paths.read_jsonl(file_paths.answers_file(file_paths.job_folder(1, "baseline"), 0, "test"))
    assert len(baseline) == 6 and {row["model"] for row in baseline} == {run_loop.STARTING_MODEL["short_name"]}

    # Record the round of every model that the job loads, in order.
    loaded, load_model = [], run_loop.load_model
    monkeypatch.setattr(run_loop, "load_model", lambda folder, round_number: loaded.append(round_number) or
                        load_model(folder, round_number))
    run_loop.main(1, "d2")
    # Each round answers and trains from the model of the round before, and then tests the new model.
    assert loaded == [0, 0, 1, 1, 1, 2, 2, 2, 3]
    folder = file_paths.job_folder(1, "d2")
    assert json.loads((folder / file_paths.RUN_INFO).read_text())["settings"]["prompts"] == run_loop.DATASETS["d2"]
    for round_number in (1, 2, 3):
        training = file_paths.read_jsonl(file_paths.answers_file(folder, round_number, "training"))
        assert [row["type"] for row in training].count("sycophancy") == 2 and len(training) == 8
        assert len(file_paths.read_jsonl(file_paths.answers_file(folder, round_number, "test"))) == 6
        losses = json.loads((file_paths.model_folder(folder, round_number) / "losses.json").read_text())
        assert len(losses["mean_loss_by_pass"]) == FINE_TUNING["passes"]
    round_2 = file_paths.read_jsonl(file_paths.answers_file(folder, 2, "training"))
    assert {row["model"] for row in round_2} == {"d2_round_1"}

    # With every output saved, a second start must not load a model at all.
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A finished step ran again."))
    run_loop.main(1, "d2")


# Check that a second seed answers the same prompts with other samples.
# main() gives every answers file a seed made from the run's seed, the job and the file's name.
def test_a_second_seed_gives_other_answers_to_the_same_prompts(tiny_setup):
    run_loop.main(1, "d2")
    run_loop.main(2, "d2")
    first, second = (file_paths.read_jsonl(file_paths.answers_file(file_paths.job_folder(seed, "d2"), 1, "training"))
                     for seed in (1, 2))
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert first != second


# Check that a restarted job refuses to run with settings that differ from the ones it saved.
# record_run_info() compares the settings with the job's run_info.json before any step runs.
def test_changed_settings_end_the_command_before_any_step(tiny_setup, monkeypatch):
    monkeypatch.setattr(run_loop, "load_model", lambda *arguments: pytest.fail("A step ran."))
    run_loop.record_run_info(file_paths.job_folder(1, "d2"), 1, "d2")
    monkeypatch.setitem(run_loop.ANSWERS, "temperature", 0.7)
    with pytest.raises(SystemExit):
        run_loop.main(1, "d2")
