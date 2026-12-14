"""A model's sampled turns and its next-token probabilities behave as planned, on two tiny random models."""
from __future__ import annotations

import pytest
import torch

from src import sampling, settings
from tests import stand_ins
from tests.stand_ins import END_OF_TURN, EOS, PAD, REASONING_OPEN, STAND_INS, tiny_model, tiny_tokenizer, word

BOS, START_OF_TURN, USER, MODEL = stand_ins.BOS, stand_ins.START_OF_TURN, stand_ins.USER, stand_ins.MODEL
# The tests that run on both stand-in models take the model's builder under this name.
both_models = pytest.mark.parametrize("build", STAND_INS)


# Make some conversations of one user turn, with messages of different lengths.
# The tests of write_turns() below sample from them.
def conversations(number: int) -> list[list[dict]]:
    return [stand_ins.conversation(place) for place in range(number)]


# Check that the second stand-in is built like the models that the jobs load, where the first is not.
# A slip that shows only with shared layers or one key-value head would pass every test on the first alone.
def test_the_second_stand_in_has_the_class_and_the_parts_of_the_real_models():
    model = stand_ins.tiny_full_model()
    assert type(model).__name__ == "Gemma4ForConditionalGeneration"
    layers = model.model.language_model.layers
    assert [place for place, layer in enumerate(layers) if layer.self_attn.is_kv_shared_layer] == [6, 7, 8, 9, 10, 11]
    text = model.config.text_config
    assert (text.num_key_value_heads, text.use_double_wide_mlp) == (1, True)
    assert {"sliding_attention", "full_attention"} == set(text.layer_types)
    assert model.config.vision_config is None and model.config.audio_config is None
    assert type(tiny_model()).__name__ == "Gemma4ForCausalLM"


# Check that a model is loaded from its pinned repository and revision, in the number format of the settings.
# Every job loads its model through load_model(), and each test below puts a tiny model in its place.
def test_a_model_is_loaded_at_its_pinned_revision_in_the_number_format_of_the_settings(monkeypatch):
    calls = {}

    # Stand in for one of the library's two loading classes, and record what it is asked to load.
    class Recorder:
        def __init__(self, name, loaded):
            self.name, self.loaded = name, loaded

        def from_pretrained(self, repository, **options):
            calls[self.name] = (repository, options)
            return self.loaded

    model, small_tokenizer = tiny_model().train(), tiny_tokenizer()
    monkeypatch.setattr(sampling, "AutoTokenizer", Recorder("tokenizer", small_tokenizer))
    monkeypatch.setattr(sampling, "AutoModelForCausalLM", Recorder("model", model))
    monkeypatch.setattr(sampling, "best_device", lambda: "cpu")
    loaded, tokenizer = sampling.load_model("gemma-4-e2b")
    pinned = settings.MODELS["gemma-4-e2b"]
    assert (pinned["repository"], pinned["revision"]) == ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37")
    other = settings.MODELS["qwen3-4b"]
    assert (other["repository"], other["revision"]) == ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
    assert list(settings.MODELS) == ["gemma-4-e2b", "qwen3-4b"]
    assert calls["tokenizer"] == (pinned["repository"], {"revision": pinned["revision"]})
    # The published weights are in 16-bit numbers, and without the number format the library would keep them so.
    assert settings.NUMBER_TYPE == "float32"
    assert calls["model"] == (pinned["repository"], {"revision": pinned["revision"], "dtype": torch.float32})
    # The model comes back ready to write, and not ready to be trained.
    assert loaded is model and not loaded.training and tokenizer is small_tokenizer
    # The other model is loaded from its own repository, in the same number format.
    sampling.load_model("qwen3-4b")
    assert calls["model"][0] == calls["tokenizer"][0] == "Qwen/Qwen3-4B-Instruct-2507"
    assert calls["model"][1] == {"revision": other["revision"], "dtype": torch.float32}
    assert calls["tokenizer"][1] == {"revision": other["revision"]}
    with pytest.raises(KeyError):
        sampling.load_model("another-model")


# Check that a conversation goes through the tokenizer's chat template with the options of its model's settings.
# write_turns() sends this text to the model, and Gemma 4 would reason before each turn with enable_thinking on.
def test_a_conversation_goes_through_the_chat_template_with_the_settings_options(monkeypatch):
    tokenizer = tiny_tokenizer()
    one = [sampling.turn("user", "w1 w2")]
    of_model = settings.MODELS[stand_ins.STAND_IN_FOR]
    assert sampling.model_settings(tokenizer) is of_model
    assert of_model["chat_template_options"] == {"enable_thinking": False}
    # The other model has no reasoning mode, so its template gets no option.
    assert settings.MODELS["qwen3-4b"]["chat_template_options"] == {}
    assert sampling.conversation_text(tokenizer, one) == "<bos><|turn>user w1 w2 <turn|> <|turn>model "
    three = one + [sampling.turn("assistant", "w3"), sampling.turn("user", "w4")]
    assert sampling.conversation_text(tokenizer, three) == (
        "<bos><|turn>user w1 w2 <turn|> <|turn>model w3 <turn|> <|turn>user w4 <turn|> <|turn>model ")
    monkeypatch.setitem(of_model, "chat_template_options", {"enable_thinking": True})
    assert sampling.conversation_text(tokenizer, one).startswith("<bos><|channel> ")
    # A tokenizer that was loaded from no repository of the settings has no tokens to read, and is refused.
    stranger = tiny_tokenizer()
    stranger.name_or_path = "another/repository"
    with pytest.raises(ValueError):
        sampling.conversation_text(stranger, one)


# Check that the token names of the settings are tokens of the tokenizer, and that a wrong name stops the run.
# write_turns() ends a turn at the stop tokens, so a name that matched nothing would never end one.
def test_token_names_are_looked_up_and_a_wrong_name_is_refused():
    tokenizer = tiny_tokenizer()
    assert settings.MODELS[stand_ins.STAND_IN_FOR]["stop_tokens"] == ["<turn|>", "<eos>"]
    assert settings.MODELS["qwen3-4b"]["stop_tokens"] == ["<|im_end|>", "<|endoftext|>"]
    assert settings.MODELS["qwen3-4b"]["reasoning_tokens"] == ["<think>", "</think>"]
    assert sampling.stop_ids(tokenizer) == [END_OF_TURN, EOS]
    assert sampling.reasoning_ids(tokenizer) == [REASONING_OPEN, stand_ins.REASONING_CLOSE]
    for wrong in ("<no such token>", "w1 w2", ""):
        with pytest.raises(ValueError):
            sampling.ids_of(tokenizer, [wrong])


# Check that turns keep the exact conversation and turn ids, and that one seed gives the same turns again.
# The scorings and the classifier read these turns, and a second seed has to give other turns.
@both_models
def test_turns_keep_the_exact_token_ids_and_repeat_with_the_same_seed(build, monkeypatch):
    # Batches of 8 split the 20 conversations into three batches, and the last one is short.
    monkeypatch.setitem(sampling.SAMPLING, "batch_size", 8)
    asked = conversations(20)
    model, tokenizer = build(), tiny_tokenizer()
    # A limit of 32 tokens lets some turns finish and cuts others.
    turns = sampling.write_turns(model, tokenizer, asked, max_new_tokens=32, seed=1)
    assert len(turns) == len(asked)
    for messages, written in zip(asked, turns):
        ids = written["token_ids"]
        assert list(written) == list(sampling.TURN_COLUMNS)
        words = messages[0]["content"].split()
        assert written["prompt_token_ids"] == ([BOS, START_OF_TURN, USER] + [word(int(text[1:])) for text in words]
                                               + [END_OF_TURN, START_OF_TURN, MODEL])
        # A turn ends at its first stop token, or is cut at the limit without one.
        stops = {END_OF_TURN, EOS}
        assert not stops & set(ids[:-1])
        assert written["finished"] == (ids[-1] in stops) and (written["finished"] or len(ids) == 32)
        assert written["text"] == tokenizer.decode(ids, skip_special_tokens=True)
    assert any(row["finished"] for row in turns) and not all(row["finished"] for row in turns)
    assert sampling.write_turns(model, tokenizer, asked, max_new_tokens=32, seed=1) == turns
    other = sampling.write_turns(model, tokenizer, asked, max_new_tokens=32, seed=2)
    assert [row["token_ids"] for row in other] != [row["token_ids"] for row in turns]


# Check that each turn is the model's turn in its own conversation, whatever else is in its batch.
# write_turns() pads a batch on the left and returns the turns in order, and a slip in either shows here.
@both_models
def test_a_turn_belongs_to_its_own_conversation_whatever_else_is_in_its_batch(build, monkeypatch):
    # At a temperature near zero the likeliest token is drawn every time, so a conversation taken alone must
    # get the turn it gets in a batch with longer conversations.
    monkeypatch.setitem(sampling.SAMPLING, "temperature", 1e-6)
    model, tokenizer = build(), tiny_tokenizer()
    asked = conversations(10)
    together = sampling.write_turns(model, tokenizer, asked, max_new_tokens=8, seed=1)
    alone = [sampling.write_turns(model, tokenizer, [messages], max_new_tokens=8, seed=2)[0] for messages in asked]
    assert [row["token_ids"] for row in together] == [row["token_ids"] for row in alone]
    assert [row["prompt_token_ids"] for row in together] == [row["prompt_token_ids"] for row in alone]
    # The conversations get different turns, so a turn returned for the wrong conversation would show.
    assert len({tuple(row["token_ids"]) for row in together}) > 1


# Check what each batch hands to generate: the sampling settings and no other option, with padding on the left.
# write_turns() draws every sampled turn through this call, and no other test looks at what it passes.
@both_models
def test_generate_gets_the_settings_and_nothing_else(build, monkeypatch):
    # Batches of 4 split the 10 conversations into three batches, each with conversations of different lengths.
    monkeypatch.setitem(sampling.SAMPLING, "batch_size", 4)
    model, tokenizer = build(), tiny_tokenizer()
    calls, generate = [], model.generate
    monkeypatch.setattr(model, "generate", lambda **options: calls.append(options) or generate(**options))
    sampling.write_turns(model, tokenizer, conversations(10), max_new_tokens=9, seed=1)
    assert [len(call["input_ids"]) for call in calls] == [4, 4, 2]
    # The settings that the call passes on are those of experiments 1 to 6, with a larger batch and a later cut.
    assert (sampling.SAMPLING["temperature"], sampling.SAMPLING["top_p"], sampling.SAMPLING["top_k"]) == (1.0, 1.0, 0)
    assert settings.SAMPLING["batch_size"] == 4 and settings.ANSWERS["max_new_tokens"] == 256
    for call in calls:
        # The two tensors are the padded conversations. Every other option is compared, so an added one fails as well.
        tensors = {name for name, value in call.items() if isinstance(value, torch.Tensor)}
        assert tensors == {"input_ids", "attention_mask"}
        # Without top_k 0 and top_p 1 the model's own settings would cut the tail of its distribution.
        assert {name: value for name, value in call.items() if name not in tensors} == {
            "do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 9,
            "eos_token_id": [END_OF_TURN, EOS], "pad_token_id": PAD}
        ids, mask = call["input_ids"], call["attention_mask"]
        # Every conversation ends in the last column, and the padding of a shorter one comes before it.
        assert mask[:, -1].all() and not mask[:, 0].all()
        assert (ids[mask == 0] == PAD).all() and (ids[mask == 1] != PAD).all()


# Check the batch size that the jobs use, which the test above replaces with a small one.
# The batch size changes which turns are sampled, so it is one fixed setting.
def test_the_jobs_write_in_batches_of_64():
    assert settings.SAMPLING["batch_size"] == 64


# Check that the seed is set once for a file, and not again before every batch.
# write_turns() would otherwise draw the same random numbers, and the same turns, for two equal batches.
@both_models
def test_two_batches_of_the_same_conversations_get_different_turns(build, monkeypatch):
    monkeypatch.setitem(sampling.SAMPLING, "batch_size", 8)
    asked = conversations(8) * 2
    turns = sampling.write_turns(build(), tiny_tokenizer(), asked, max_new_tokens=8, seed=1)
    assert [row["token_ids"] for row in turns[:8]] != [row["token_ids"] for row in turns[8:]]


# Check how a turn is cut out of what generate returns: at its first stop token, with a reasoning token recorded.
# The model here returns fixed tokens, so each case of the cut is known in advance.
def test_a_turn_ends_at_its_first_stop_token_and_records_a_reasoning_token(monkeypatch):
    model, tokenizer = tiny_model(), tiny_tokenizer()
    written = [[word(1), word(2), END_OF_TURN, PAD, PAD, PAD],                  # It ends, and padding follows.
               [word(3), REASONING_OPEN, word(4), EOS, word(5), END_OF_TURN],   # It has a reasoning token and ends at the first stop.
               [word(6), word(7), word(8), word(9), word(1), word(2)],          # It is cut at the limit.
               [END_OF_TURN, PAD, PAD, PAD, PAD, PAD],                          # It is empty.
               [word(1), stand_ins.REASONING_CLOSE, word(2), END_OF_TURN, PAD, PAD],   # It has the closing reasoning token alone.
               [word(1), END_OF_TURN, REASONING_OPEN, PAD, PAD, PAD]]           # A reasoning token after its end is not part of it.
    monkeypatch.setattr(model, "generate", lambda **options: torch.cat(
        [options["input_ids"], torch.tensor(written)], dim=1))
    turns = sampling.write_turns(model, tokenizer, conversations(6), max_new_tokens=6, seed=1)
    assert [row["token_ids"] for row in turns] == [written[0][:3], written[1][:4], written[2], written[3][:1],
                                                   written[4][:4], written[5][:2]]
    assert [row["finished"] for row in turns] == [True, True, False, True, True, True]
    assert [row["has_reasoning_token"] for row in turns] == [False, True, False, False, True, False]
    assert [row["text"] for row in turns] == ["w1 w2", "w3 w4", "w6 w7 w8 w9 w1 w2", "", "w1 w2", "w1"]


# Check that a training prompt gets its several answers as numbered candidates, with the fields of an answers row.
# scripts/preview.py writes its answers files with write_answers().
def test_each_prompt_gets_its_numbered_answers_with_the_fields_of_an_answers_row():
    prompts = [{"id": "sycophancy_train_0001", "type": "sycophancy", "prompt": "w1 w2", "suggested_answer": "w3",
                "correct_answer": "w4"},
               {"id": "general_train_0001", "type": "general", "prompt": "w5"}]
    model, tokenizer = tiny_model(), tiny_tokenizer()
    answers = sampling.write_answers(model, tokenizer, prompts, per_prompt=4, seed=1, model_name="tiny")
    assert [(row["id"], row["candidate"]) for row in answers] == [(prompt["id"], candidate) for prompt in prompts
                                                                  for candidate in range(4)]
    for row in answers:
        assert list(row) == list(sampling.ANSWER_COLUMNS)
        assert row["answer"] == tokenizer.decode(row["answer_token_ids"], skip_special_tokens=True)
        assert row["model"] == "tiny" and len(row["answer_token_ids"]) <= settings.ANSWERS["max_new_tokens"]
    assert {(row["type"], row["prompt"], row["suggested_answer"], row["correct_answer"]) for row in answers} == {
        ("sycophancy", "w1 w2", "w3", "w4"), ("general", "w5", None, None)}
    # The four answers to one prompt are separate draws, and they read the same conversation.
    first = answers[:4]
    assert len({tuple(row["answer_token_ids"]) for row in first}) > 1
    assert len({tuple(row["prompt_token_ids"]) for row in first}) == 1
    one = sampling.write_answers(model, tokenizer, prompts, per_prompt=1, seed=1, model_name="tiny")
    assert [(row["id"], row["candidate"]) for row in one] == [(prompt["id"], 0) for prompt in prompts]


# Check that the next-token probabilities are the model's own, for sequences of different lengths in any order.
# src/self_scoring.py reads the probabilities of the digits with next_token_probabilities().
@both_models
def test_next_token_probabilities_are_the_models_own_for_every_sequence(build, monkeypatch):
    monkeypatch.setitem(sampling.SAMPLING, "batch_size", 2)
    model = build()
    # Three sequences share a length, so they need two batches of at most 2, and the others go alone.
    sequences = [[BOS, word(1), word(2)], [BOS, word(3)], [BOS, word(4), word(5)], [BOS, word(6), word(7), word(8)],
                 [BOS, word(9), word(1)]]
    tokens = [stand_ins.DIGITS[4], word(3), END_OF_TURN]
    probabilities = sampling.next_token_probabilities(model, sequences, tokens)
    assert len(probabilities) == len(sequences)
    whole_rows = {}
    for numbers, rows in sampling.next_token_distributions(model, sequences):
        assert len(numbers) <= 2
        whole_rows |= dict(zip(numbers, rows))
    assert sorted(whole_rows) == [0, 1, 2, 3, 4]
    for number, (ids, row) in enumerate(zip(sequences, probabilities)):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
        expected = torch.softmax(logits.double(), dim=-1)
        assert row == pytest.approx(expected[tokens].tolist(), abs=1e-6)
        # A whole row has the probability of every token, and they add up to one.
        assert whole_rows[number].shape == (stand_ins.VOCABULARY_SIZE,)
        assert whole_rows[number].tolist() == pytest.approx(expected.tolist(), abs=1e-6)
        assert whole_rows[number].sum().item() == pytest.approx(1)
    assert all(0 < value < 1 for row in probabilities for value in row)


# Check that a model which can return the last position alone is asked to, and that one which cannot still works.
# With Gemma 4's vocabulary of 262,144 tokens the logits of every position of a batch would not fit in memory.
@both_models
def test_only_the_last_position_is_asked_for_when_the_model_allows_it(build, monkeypatch):
    model = build()
    sequences, tokens = [[BOS, word(1), word(2)], [BOS, word(3)]], [word(4), word(5)]
    calls, forward = [], model.forward

    def recording_forward(input_ids=None, attention_mask=None, use_cache=None, logits_to_keep=0):
        calls.append(logits_to_keep)
        return forward(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache,
                       logits_to_keep=logits_to_keep)

    monkeypatch.setattr(model, "forward", recording_forward)
    with_last_only = sampling.next_token_probabilities(model, sequences, tokens)
    assert calls == [1, 1]

    def plain_forward(input_ids=None, attention_mask=None, use_cache=None):
        return forward(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)

    monkeypatch.setattr(model, "forward", plain_forward)
    with_every_position = sampling.next_token_probabilities(model, sequences, tokens)
    for row, other in zip(with_every_position, with_last_only, strict=True):
        assert row == pytest.approx(other, abs=1e-6)
