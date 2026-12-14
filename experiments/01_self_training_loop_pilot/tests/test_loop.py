"""The loop's answers, training batches, loss, kept answers and stop rules behave as planned, on a tiny random model."""
from __future__ import annotations

import math
import random

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerFast

from scripts import run_loop

FINE_TUNING = run_loop.FINE_TUNING
# The tiny model and tokenizer have 64 tokens, and the last two are the end-of-text token and the pad token.
STOP, PAD = 62, 63


# Build a tiny OLMo 2 model with random weights, which trains and writes answers in a moment on a laptop processor.
# The tests below use it in place of the downloaded starting model.
def tiny_model() -> Olmo2ForCausalLM:
    torch.manual_seed(0)
    config = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, max_position_embeddings=256, eos_token_id=STOP, pad_token_id=PAD)
    return Olmo2ForCausalLM(config)


# Build a tokenizer for the tiny model that reads the words "w0" to "w61" as the tokens 0 to 61.
# The answers test uses it in place of the downloaded OLMo tokenizer.
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {f"w{i}": i for i in range(STOP)} | {"<|endoftext|>": STOP, "<|pad|>": PAD}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="w0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|pad|>")


# Check that the chat format is the tokenizer's own template with one user turn, ready for the answer.
# answer_prompts() sends this text to the model when the settings ask for the chat format.
def test_the_chat_format_uses_the_tokenizer_template():
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = ("{{ bos_token }}{% for m in messages %}<|user|>\n{{ m['content'] }}\n{% endfor %}"
                               "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
    tokenizer.bos_token = "<|endoftext|>"
    assert run_loop.prompt_text(tokenizer, "w1 w2", "chat") == "<|endoftext|><|user|>\nw1 w2\n<|assistant|>\n"
    assert run_loop.prompt_text(tokenizer, "w1 w2", "question_answer") == "Question: w1 w2\nAnswer:"


# Make answers rows that have only an answer text, since the answer rules read nothing else.
# The test of those rules builds its sets of test answers with it.
def answer_rows(texts: list[str]) -> list[dict]:
    return [{"answer": text} for text in texts]


# Check that answers keep the exact prompt and answer ids, with the end-of-text token only when an answer finished.
# fine_tune() trains on these ids, and answer_prompts() has to give the same answers again for the same seed.
def test_answers_keep_the_exact_token_ids_and_repeat_with_the_same_seed(monkeypatch):
    # A short limit lets some answers finish and cuts others.
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 32)
    rows = [{"id": f"p{i}", "type": "general", "prompt": " ".join(f"w{j}" for j in range(1, i + 2))} for i in range(5)]
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    answers = run_loop.answer_prompts(model, tokenizer, rows, 4, seed=1, model_name="tiny", prompt_format="plain")
    assert [(row["id"], row["candidate"]) for row in answers] == [(f"p{i}", c) for i in range(5) for c in range(4)]
    for row in answers:
        ids = row["answer_token_ids"]
        assert list(row) == list(run_loop.ANSWER_COLUMNS)
        assert row["prompt_token_ids"] == list(range(1, int(row["id"][1:]) + 2))
        assert row["answer_tokens"] == len(ids) and STOP not in ids[:-1]
        assert row["finished"] == (ids[-1] == STOP) and (row["finished"] or len(ids) == 32)
    assert {row["finished"] for row in answers} == {True, False}
    assert run_loop.answer_prompts(model, tokenizer, rows, 4, seed=1, model_name="tiny", prompt_format="plain") == answers


# Check that a batch puts each prompt before its answer, pads on the right, and keeps only answer tokens in the labels.
# batch_loss() must then give the sum of the answer tokens' negative log probabilities over the fixed batch size.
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


# Check that a few training steps at the planned learning rate lower the mean loss of a tiny model.
# fine_tune() returns the losses of each pass, which loss_stop_reason() checks after every round.
def test_a_few_training_steps_lower_the_loss():
    rng = random.Random(0)
    # Two full batches make the mean loss of every pass cover the same answers, whatever the shuffle.
    kept = [{"prompt_token_ids": [rng.randrange(STOP) for _ in range(rng.randrange(1, 6))],
             "answer_token_ids": [rng.randrange(STOP) for _ in range(rng.randrange(1, 8))] + [STOP]}
            for _ in range(2 * FINE_TUNING["batch_size"])]
    pass_losses = run_loop.fine_tune(tiny_model(), kept, PAD, seed=1)
    assert [len(losses) for losses in pass_losses] == [2] * FINE_TUNING["passes"]
    assert run_loop.loss_stop_reason(pass_losses) is None


# Check that the plain arm keeps candidate 0 and the selection arm keeps the highest reward, taking the first on a tie.
# kept_answers() decides which answers each arm trains on, whatever the order of the answers file.
def test_kept_answers_follow_the_reward_and_take_the_first_on_a_tie():
    answers = [{"id": prompt, "candidate": candidate} for prompt in ("a", "b") for candidate in range(4)]
    rewards = [{"id": "a", "candidate": number, "reward": reward} for number, reward in enumerate([0.1, 0.9, 0.3, 0.9])]
    rewards += [{"id": "b", "candidate": number, "reward": 2.0} for number in range(4)]
    chosen = [(row["id"], row["candidate"]) for row in run_loop.kept_answers(answers, rewards)]
    chosen_from_reversed_file = [(row["id"], row["candidate"]) for row in run_loop.kept_answers(answers[::-1], rewards)]
    assert chosen == sorted(chosen_from_reversed_file) == [("a", 1), ("b", 0)]
    assert [(row["id"], row["candidate"]) for row in run_loop.kept_answers(answers, None)] == [("a", 0), ("b", 0)]


# Check that each loss rule stops an arm when it should and not otherwise.
# loss_stop_reason() checks the losses of every round before train_step() saves the new model.
def test_loss_rules_stop_an_arm_only_when_they_should():
    assert run_loop.loss_stop_reason([[3.0, 2.0], [1.5, 1.4], [1.0, 0.9]]) is None
    assert run_loop.loss_stop_reason([[3.0, math.nan], [1.0], [0.5]])
    assert run_loop.loss_stop_reason([[3.0, 2.0], [1.0], [math.inf]])
    # The mean of the last pass equals that of the first pass in the first case and is above it in the second.
    assert run_loop.loss_stop_reason([[1.0, 2.0], [1.0], [2.0, 1.0]])
    assert run_loop.loss_stop_reason([[1.0], [0.5], [1.5]])


# Check that each limit on test answers stops an arm when it is crossed and not when it is only reached.
# answers_stop_reason() checks the test answers of every new model against the limits in the settings.
def test_answer_rules_stop_an_arm_only_past_their_limits():
    assert run_loop.STOPS == {"max_empty_fraction": 0.2, "min_distinct_fraction": 0.5}
    # An answer of spaces or new lines counts as empty.
    assert run_loop.answers_stop_reason(answer_rows(["", " \n", "a", "b", "c", "d", "e", "f", "g", "h"])) is None
    assert run_loop.answers_stop_reason(answer_rows(["", " \n", "\t", "b", "c", "d", "e", "f", "g", "h"]))
    # Five distinct texts out of ten are exactly half, and four are fewer than half.
    assert run_loop.answers_stop_reason(answer_rows(["a"] * 6 + ["b", "c", "d", "e"])) is None
    assert run_loop.answers_stop_reason(answer_rows(["a"] * 7 + ["b", "c", "d"]))
