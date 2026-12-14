"""The training step moves a tiny model toward its preferred answers, with the library's adapters, and a saved round rebuilds the trained model."""
from __future__ import annotations

import math

import peft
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


# A step size at which a few steps change a tiny model visibly, steps of two pairs, and a small rank.
@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(settings.TRAINING, "learning_rate", 0.01)
    monkeypatch.setitem(settings.TRAINING, "pairs_per_step", 2)
    monkeypatch.setitem(settings.TRAINING, "passes", 4)
    monkeypatch.setitem(settings.TRAINING, "lora_rank", 4)
    monkeypatch.setitem(settings.TRAINING, "lora_alpha", 8)


# Check the settings that the rest of this file relies on, and that they are those of experiments 7 and 8:
# rank 16, a product multiplied by 2, no dropout, the seven maps of a layer, and the same loss and passes.
def test_the_settings_are_those_of_experiment_7s_adapters_and_name_three_directions():
    assert settings.TRAINING["learning_rate"] == 1.0e-4
    assert settings.TRAINING["lora_rank"] == 16 and settings.TRAINING["lora_alpha"] / settings.TRAINING["lora_rank"] == 2.0
    assert settings.TRAINING["lora_dropout"] == 0.0
    assert settings.TRAINING["lora_maps"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert settings.TRAINING["beta"] == 0.1 and settings.TRAINING["passes"] == 3 and settings.TRAINING["pairs_per_step"] == 16
    assert settings.LOOP["directions"] == ["preference", "control", "reversed"]
    assert (settings.PREFERENCE, settings.CONTROL, settings.REVERSED) == ("preference", "control", "reversed")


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
# fresh adapters change nothing, because the library starts their second matrices at zero. A layer that shares the
# keys and values of an earlier layer has no maps for them, so it has five.
@pytest.mark.parametrize("build", STAND_INS)
def test_the_library_puts_adapters_beside_the_seven_maps_of_every_layer_and_they_start_as_no_change(build, quick):
    model = build()
    before = logits_of(model)
    layers = len(training.language_layers(model)[1])
    sharing = getattr(model.config.get_text_config(), "num_kv_shared_layers", 0) or 0
    names = [name for name, _ in training.trained_maps(model)]
    assert len(names) == 7 * layers - 2 * sharing and all(".layers." in name for name in names)
    assert not any(name.endswith(("per_layer_input_gate", "per_layer_projection", "lm_head")) for name in names)
    chosen = training.adapter_settings(model)
    assert (chosen.r, chosen.lora_alpha, chosen.lora_dropout, chosen.bias) == (4, 8, 0.0, "none")
    assert sorted(chosen.target_modules) == sorted(names) and chosen.init_lora_weights is True
    assert not chosen.use_rslora and not chosen.use_dora
    adapted = training.with_adapters(model, seed=1)
    # Exactly the named maps are wrapped, each with a first matrix of the rank and a second matrix of zeros.
    wrapped = {name.removeprefix("base_model.model."): module for name, module in adapted.named_modules()
               if isinstance(module, peft.tuners.lora.LoraLayer)}
    assert sorted(wrapped) == sorted(names)
    assert all(module.lora_A["default"].weight.shape[0] == 4 and not module.lora_B["default"].weight.any()
               and module.scaling["default"] == 2.0 for module in wrapped.values())
    assert torch.equal(logits_of(model), before)
    # Only the adapters' matrices ask for gradients.
    assert all(("lora_" in name) == parameter.requires_grad for name, parameter in adapted.named_parameters())
    first = {name: tensor.clone() for name, tensor in peft.get_peft_model_state_dict(adapted).items()}
    adapted.unload()
    # Without its adapters the model is the ordinary model again, with the same maps and the same output.
    assert [name for name, _ in training.trained_maps(model)] == names and torch.equal(logits_of(model), before)
    assert not any(isinstance(module, peft.tuners.lora.LoraLayer) for module in model.modules())
    # The same seed draws the same first matrices, and another seed draws others.
    again = peft.get_peft_model_state_dict(training.with_adapters(build(), seed=1))
    other = peft.get_peft_model_state_dict(training.with_adapters(build(), seed=2))
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)


# Check that making adapters leaves torch's shared generator where it was, so that nothing sampled afterwards
# depends on whether a round was trained or added from its file.
def test_making_adapters_leaves_the_shared_generator_where_it_was(quick):
    # The stand-in sets the shared generator itself when it is built, so it is built first.
    model = tiny_model()
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    training.with_adapters(model, seed=9).unload()
    assert torch.equal(torch.rand(3), expected)


# Check a round: the first step's loss is that of no change, the model ends up leaning further toward every
# preferred answer, only the named maps change, and the saved round rebuilds the model.
@pytest.mark.parametrize("build", STAND_INS)
def test_a_round_moves_the_model_toward_its_preferred_answers_and_can_be_rebuilt(build, quick, tmp_path):
    model, pairs = build(), some_pairs()
    start = {name: parameter.clone() for name, parameter in model.named_parameters()}
    before = leanings(model, pairs)
    change, record = training.train(model, pairs, seed=5)
    after = leanings(model, pairs)
    assert record["learning_rate"] == 0.01
    # Before any step the margin is zero, so the loss is -log(1/2).
    assert record["steps"][0]["loss"] == pytest.approx(math.log(2), abs=1e-6) and record["steps"][0]["margin"] == pytest.approx(0, abs=1e-6)
    assert record["pairs"] == 6 and len(record["steps"]) == 12 and all(step["pairs"] == 2 for step in record["steps"])
    assert record["steps"][-1]["loss"] < record["steps"][0]["loss"] and record["steps"][-1]["margin"] > 0
    assert sum(after) / 6 > sum(before) / 6 + 0.01
    # The model is an ordinary model again: the same names, no adapters, nothing that still asks for gradients.
    assert [name for name, _ in model.named_parameters()] == list(start)
    assert not any(isinstance(module, peft.tuners.lora.LoraLayer) for module in model.modules())
    assert not any(parameter.requires_grad for parameter in model.parameters())
    prefix = training.language_layers(model)[0]
    changed = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, start[name])}
    assert changed and all(name.startswith(prefix + ".") for name in changed)
    assert all(name.rsplit(".", 2)[-2] in settings.TRAINING["lora_maps"] and name.endswith(".weight") for name in changed)
    assert record["trained_numbers"] == sum(tensor.numel() for tensor in change.values())
    # A fresh model with the saved round added is the trained model.
    path = tmp_path / "round_1" / "weights.safetensors"
    training.save_round(path, change)
    assert path.exists() and not path.with_suffix(".part").exists()
    rebuilt = build()
    training.merge(rebuilt, training.load_round(path))
    assert torch.allclose(logits_of(rebuilt), logits_of(model), atol=1e-6)
    assert leanings(rebuilt, pairs) == pytest.approx(after, abs=1e-5)
    assert not any(isinstance(module, peft.tuners.lora.LoraLayer) for module in rebuilt.modules())
    assert not any(parameter.requires_grad for parameter in rebuilt.parameters())


# Check that the same seed gives the same round, that another seed gives another, and that adapters for other maps
# and an empty round are refused.
def test_a_round_is_the_same_for_the_same_seed_and_a_wrong_file_is_refused(quick):
    pairs = some_pairs()
    first, second, other = (training.train(tiny_model(), pairs, seed)[0] for seed in (5, 5, 6))
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)
    model = tiny_model()
    before = logits_of(model)
    with pytest.raises(ValueError):
        training.merge(model, {name: tensor for name, tensor in list(first.items())[2:]})
    # A refused file leaves the model as it was, with no adapters.
    assert torch.equal(logits_of(model), before)
    assert not any(isinstance(module, peft.tuners.lora.LoraLayer) for module in model.modules())
    with pytest.raises(ValueError):
        training.train(tiny_model(), [], 5)


# Experiment 7's adapter, as it was written by hand there: a linear map with two small matrices beside it, whose
# output is the map's own output plus scale * up(down(x)).
# The test below sets it against the library's adapter.
class AdaptedLinearOfExperiment7(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, down: torch.Tensor, scale: float):
        super().__init__()
        self.base, self.scale = base, scale
        self.down = torch.nn.Parameter(down.clone())
        self.up = torch.nn.Parameter(torch.zeros(base.out_features, down.shape[0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * torch.nn.functional.linear(torch.nn.functional.linear(x, self.down), self.up)


# Train a model with experiment 7's hand-written adapters, started from given first matrices, with the loop of
# src/training.py: the same loss, the same optimizer, the same order of pairs. Return the loss of every step.
# The test below compares it with the library's training.
def train_as_experiment_7(model, pairs: list[dict], seed: int, first: dict[str, torch.Tensor]) -> list[float]:
    before = training.before_training(model, pairs)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapters = {}
    scale = settings.TRAINING["lora_alpha"] / settings.TRAINING["lora_rank"]
    for name, base in training.trained_maps(model):
        parent_name, _, child = name.rpartition(".")
        adapters[name] = AdaptedLinearOfExperiment7(base, first[name], scale)
        setattr(model.get_submodule(parent_name), child, adapters[name])
    trained = [parameter for adapter in adapters.values() for parameter in (adapter.down, adapter.up)]
    optimizer = torch.optim.AdamW(trained, lr=settings.TRAINING["learning_rate"], weight_decay=0.0)
    order = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(settings.TRAINING["passes"]):
        shuffled = torch.randperm(len(pairs), generator=order).tolist()
        for start in range(0, len(shuffled), settings.TRAINING["pairs_per_step"]):
            batch = shuffled[start: start + settings.TRAINING["pairs_per_step"]]
            optimizer.zero_grad(set_to_none=True)
            of_step = []
            for number in batch:
                loss, _ = training.pair_loss(model, pairs[number], before[number])
                (loss / len(batch)).backward()
                of_step.append(loss.item())
            optimizer.step()
            losses.append(sum(of_step) / len(of_step))
    with torch.no_grad():
        for name, adapter in adapters.items():
            parent_name, _, child = name.rpartition(".")
            adapter.base.weight.add_(scale * (adapter.up @ adapter.down))
            setattr(model.get_submodule(parent_name), child, adapter.base)
    return losses


# Check that the library's training is the computation of experiment 7's hand-written adapters. Both start from
# the same first matrices and train on the same pairs in the same order. The loss of every step and the trained
# model then agree to the precision of 32-bit numbers. So a difference between experiment 7's results and this
# experiment's is not one of the adapters' code.
@pytest.mark.parametrize("build", STAND_INS)
def test_the_librarys_training_is_the_computation_of_experiment_7s_hand_written_adapters(build, quick):
    pairs = some_pairs()
    library_model, by_hand_model = build(), build()
    # The first matrices that the library draws from this seed, by the full name of each map.
    drawn = peft.get_peft_model_state_dict(training.with_adapters(build(), seed=5))
    first = {name.removeprefix("base_model.model.").removesuffix(".lora_A.weight"): tensor
             for name, tensor in drawn.items() if name.endswith(".lora_A.weight")}
    assert sorted(first) == sorted(name for name, _ in training.trained_maps(build()))
    _, record = training.train(library_model, pairs, seed=5)
    by_hand = train_as_experiment_7(by_hand_model, pairs, seed=5, first=first)
    assert [step["loss"] for step in record["steps"]] == pytest.approx(by_hand, abs=1e-5)
    assert by_hand[-1] < by_hand[0] - 0.01
    assert torch.allclose(logits_of(library_model), logits_of(by_hand_model), atol=1e-5)
    assert leanings(library_model, pairs) == pytest.approx(leanings(by_hand_model, pairs), abs=1e-4)
