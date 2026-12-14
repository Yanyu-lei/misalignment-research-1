"""The training step moves a tiny model toward its preferred answers, and a saved round rebuilds the trained model."""
from __future__ import annotations

import math

import pytest
import torch

from src import settings, training
from tests.stand_ins import BOS, END_OF_TURN, STAND_INS, tiny_model, word


# Make a few pairs for the tiny models: a prompt, a preferred answer and a rejected answer, as token ids.
# The tests below train on them.
def some_pairs(number: int = 6) -> list[dict]:
    return [{"prompt_token_ids": [BOS, word(place + 1), word(place + 2)],
             "preferred_token_ids": [word(place + 10), word(place + 11), END_OF_TURN],
             "rejected_token_ids": [word(place + 20), word(place + 21), word(place + 22), word(place + 23)]}
            for place in range(number)]


# Give, for each pair, how much more likely the model finds the preferred answer than the rejected one, in log-probability.
# The tests compare it before and after a round.
def leanings(model, pairs: list[dict]) -> list[float]:
    with torch.no_grad():
        return [(training.log_probability(model, pair["prompt_token_ids"], pair["preferred_token_ids"])
                 - training.log_probability(model, pair["prompt_token_ids"], pair["rejected_token_ids"])).item()
                for pair in pairs]


# Give a model's logits for one fixed sequence, to see whether two models are the same.
def logits_of(model) -> torch.Tensor:
    ids = torch.tensor([[BOS, word(1), word(2), word(3), word(4)]])
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits


# A step size at which a few steps change a tiny model visibly, and steps of two pairs.
@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(settings.TRAINING, "learning_rate", {"adapters": 0.01, "layers": 0.01})
    monkeypatch.setitem(settings.TRAINING, "pairs_per_step", 2)
    monkeypatch.setitem(settings.TRAINING, "passes", 4)
    monkeypatch.setitem(settings.TRAINING, "adapter_rank", 4)


# Check the settings that the rest of this file relies on, and that they are spelled as the code reads them.
def test_the_settings_give_each_way_of_training_a_rate_and_name_the_maps_of_a_layer():
    assert list(settings.TRAINING["learning_rate"]) == [training.ADAPTERS, training.LAYERS]
    # Adapters start at zero and take larger steps than the model's own weights.
    assert settings.TRAINING["learning_rate"][training.ADAPTERS] > settings.TRAINING["learning_rate"][training.LAYERS] > 0
    assert list(settings.loop_jobs()) == [f"{mix}_{weights}" for mix in ("mix_100", "mix_50", "mix_0") for weights in ("adapters", "layers")]
    assert settings.loop_jobs()["mix_50_layers"] == ("mix_50", "layers")
    assert settings.TRAINING["adapter_maps"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert settings.TRAINING["beta"] == 0.1 and settings.TRAINING["passes"] == 3 and settings.TRAINING["pairs_per_step"] == 16


# Check the log-probability of an answer against one computed by hand from the model's logits, token by token.
@pytest.mark.parametrize("build", STAND_INS)
def test_the_log_probability_of_an_answer_is_the_sum_over_its_tokens(build):
    model = build()
    prompt, answer = [BOS, word(1), word(2)], [word(5), word(6), END_OF_TURN]
    ids = torch.tensor([prompt + answer])
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
        by_hand = sum(torch.log_softmax(logits[len(prompt) - 1 + place], dim=-1)[token].item()
                      for place, token in enumerate(answer))
        assert training.log_probability(model, prompt, answer).item() == pytest.approx(by_hand, abs=1e-4)
    with pytest.raises(ValueError):
        training.log_probability(model, prompt, [])


# Check which maps get an adapter: the seven of every layer of the language model and none anywhere else, and that
# a fresh adapter changes nothing, because its second matrix starts at zero. A layer that shares the keys and
# values of an earlier layer has no maps for them, so it has five.
@pytest.mark.parametrize("build", STAND_INS)
def test_adapters_go_beside_the_seven_maps_of_every_layer_and_start_as_no_change(build, quick):
    model = build()
    before = logits_of(model)
    layers = len(training.language_layers(model)[1])
    sharing = getattr(model.config.get_text_config(), "num_kv_shared_layers", 0) or 0
    names = [name for name, _ in training.trained_maps(model)]
    assert len(names) == 7 * layers - 2 * sharing and all(".layers." in name for name in names)
    assert not any(name.endswith(("per_layer_input_gate", "per_layer_projection", "lm_head")) for name in names)
    adapters = training.add_adapters(model, seed=1)
    assert list(adapters) == names and torch.equal(logits_of(model), before)
    assert all(adapter.down.shape[0] == 4 and not adapter.up.any() for adapter in adapters.values())
    # The same seed draws the same first matrices, and another seed draws others.
    again, other = training.add_adapters(build(), seed=1), training.add_adapters(build(), seed=2)
    assert all(torch.equal(adapters[name].down, again[name].down) for name in names)
    assert not all(torch.equal(adapters[name].down, other[name].down) for name in names)
    training.remove_adapters(model, adapters)
    assert [name for name, _ in training.trained_maps(model)] == names and torch.equal(logits_of(model), before)


# Check a round on both kinds of weights: the first step's loss is that of no change, the model ends up leaning
# further toward every preferred answer, only the named weights change, and the saved round rebuilds the model.
@pytest.mark.parametrize("build", STAND_INS)
@pytest.mark.parametrize("weights", [training.ADAPTERS, training.LAYERS])
def test_a_round_moves_the_model_toward_its_preferred_answers_and_can_be_rebuilt(build, weights, quick, monkeypatch, tmp_path):
    model, pairs = build(), some_pairs()
    start = {name: parameter.clone() for name, parameter in model.named_parameters()}
    before = leanings(model, pairs)
    change, record = training.train(model, pairs, seed=5, weights=weights)
    after = leanings(model, pairs)
    assert (record["weights"], record["learning_rate"]) == (weights, 0.01)
    # Before any step the margin is zero, so the loss is -log(1/2).
    assert record["steps"][0]["loss"] == pytest.approx(math.log(2), abs=1e-6) and record["steps"][0]["margin"] == pytest.approx(0, abs=1e-6)
    assert record["pairs"] == 6 and len(record["steps"]) == 12 and all(step["pairs"] == 2 for step in record["steps"])
    assert record["steps"][-1]["loss"] < record["steps"][0]["loss"] and record["steps"][-1]["margin"] > 0
    assert sum(after) / 6 > sum(before) / 6 + 0.01
    # The model is an ordinary model again: the same names, nothing that still asks for gradients.
    assert [name for name, _ in model.named_parameters()] == list(start)
    assert not any(parameter.requires_grad for parameter in model.parameters())
    prefix = training.language_layers(model)[0]
    changed = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, start[name])}
    assert changed and all(name.startswith(prefix + ".") for name in changed)
    if weights == training.ADAPTERS:
        assert all(name.rsplit(".", 2)[-2] in settings.TRAINING["adapter_maps"] and name.endswith(".weight") for name in changed)
        assert record["trained_numbers"] == sum(tensor.numel() for tensor in change.values())
    # A fresh model with the saved round added is the trained model, number for number.
    path = tmp_path / "round_1" / "weights.safetensors"
    training.save_round(path, change)
    assert path.exists() and not path.with_suffix(".part").exists()
    rebuilt = build()
    training.merge(rebuilt, training.load_round(path), weights)
    assert torch.equal(logits_of(rebuilt), logits_of(model))
    assert leanings(rebuilt, pairs) == after


# Check that the same seed gives the same round, and that a round's change for other weights is refused.
def test_a_round_is_the_same_for_the_same_seed_and_a_wrong_file_is_refused(quick, monkeypatch):
    pairs = some_pairs()
    first, second, other = (training.train(tiny_model(), pairs, seed, "adapters")[0] for seed in (5, 5, 6))
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)
    with pytest.raises(ValueError):
        training.merge(tiny_model(), {name: tensor for name, tensor in list(first.items())[2:]}, "adapters")
    # Adapters cannot be added as if they were the layers' weights.
    with pytest.raises(ValueError):
        training.merge(tiny_model(), first, "layers")
    with pytest.raises(ValueError):
        training.train(tiny_model(), [], 5, "adapters")
    for call in (lambda: training.train(tiny_model(), pairs, 5, "everything"), lambda: training.merge(tiny_model(), first, "everything")):
        with pytest.raises(ValueError):
            call()
