"""Train a model toward the answers it scored highest and away from the answers it scored lowest.

One round of the loop trains on pairs. A pair is a prompt with two of the model's own answers to it: the
preferred one, which the model's self-scores put highest, and the rejected one, which they put lowest. The
training step is direct preference optimization (Rafailov and others, arXiv 2305.18290). Its loss for one pair is

    -log sigmoid(beta * ((log p(preferred) - log p_before(preferred)) - (log p(rejected) - log p_before(rejected))))

where p is the model that is being trained and p_before is the same model before the round's training. So the
loss falls as the model makes its preferred answer more likely and its rejected answer less likely than it did
before, and beta says how much a given change counts.

Two sets of weights can be trained, and a job's name says which. "adapters" leaves every weight of the model as it is
while it trains and adds a low-rank adapter to each linear map of the layers' attention and of the layers between
attention: two small matrices whose product is added to the map. After the round the product is added into the
model's weights, so the model that writes the next round's answers is an ordinary model again. "layers" trains
every weight of the language model's layers and leaves the embeddings as they are.

Nothing in this file reads a probability of the classifier.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src import settings

TRAINING = settings.TRAINING
ADAPTERS, LAYERS = "adapters", "layers"


# Give the language model's layers, which both stand-in classes and the real model keep under different names.
# trained_maps() and train() find the weights that a round trains through it.
def language_layers(model) -> tuple[str, torch.nn.Module]:
    for name in ("model.language_model.layers", "model.layers"):
        try:
            return name, model.get_submodule(name)
        except AttributeError:
            continue
    raise ValueError("This model has no language layers under a name that the training knows.")


# List the linear maps that get an adapter: those of the layers' attention and of the layers between attention,
# by the names in the settings. Each comes with its full name in the model.
# add_adapters() wraps them, and merge() adds a saved round into them.
def trained_maps(model) -> list[tuple[str, torch.nn.Linear]]:
    prefix, layers = language_layers(model)
    maps = [(f"{prefix}.{name}", module) for name, module in layers.named_modules()
            if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in TRAINING["adapter_maps"]]
    if not maps:
        raise ValueError("No linear map of the layers has one of the names in training.adapter_maps.")
    return maps


# A linear map with a low-rank adapter beside it. Its output is the map's own output plus scale * up(down(x)).
# The up matrix starts at zero, so a fresh adapter changes nothing.
class AdaptedLinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, rank: int, scale: float, generator: torch.Generator):
        super().__init__()
        self.base, self.scale = base, scale
        down = torch.empty(rank, base.in_features, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(down, a=math.sqrt(5), generator=generator)
        self.down = torch.nn.Parameter(down.to(base.weight.device, base.weight.dtype))
        self.up = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device,
                                                 dtype=base.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * torch.nn.functional.linear(torch.nn.functional.linear(x, self.down), self.up)


# Put an adapter beside every map of trained_maps(), and return the adapters by the full names of their maps.
# The adapters' first matrices are drawn on the processor from the seed, so a round starts the same on any device.
# train() calls it before a round that trains adapters.
def add_adapters(model, seed: int) -> dict[str, AdaptedLinear]:
    generator = torch.Generator().manual_seed(seed)
    adapters = {}
    for name, base in trained_maps(model):
        parent_name, _, child = name.rpartition(".")
        adapters[name] = AdaptedLinear(base, TRAINING["adapter_rank"], TRAINING["adapter_scale"], generator)
        setattr(model.get_submodule(parent_name), child, adapters[name])
    return adapters


# Take the adapters out again and put each map back in its place, unchanged.
# train() calls it after a round, before the round's change is added into the weights by merge().
def remove_adapters(model, adapters: dict[str, AdaptedLinear]) -> None:
    for name, adapter in adapters.items():
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, adapter.base)


# Add one round's saved change into a model's weights. For adapters the change of a map is scale * up @ down,
# and for layers the saved weights replace the model's.
# train() calls it at the end of a round, and scripts/run_loop.py calls it for every finished round when a job
# starts again, in the order of the rounds, so a model can be rebuilt from the starting model and the saved rounds.
def merge(model, saved: dict[str, torch.Tensor], weights: str) -> None:
    if weights == ADAPTERS:
        maps = dict(trained_maps(model))
        if {name.rsplit(".", 1)[0] for name in saved} != set(maps):
            raise ValueError("The saved adapters are not for the maps that the settings name in this model.")
        with torch.no_grad():
            for name, base in maps.items():
                up, down = saved[f"{name}.up"], saved[f"{name}.down"]
                change = TRAINING["adapter_scale"] * (up.to(base.weight.device, base.weight.dtype)
                                                      @ down.to(base.weight.device, base.weight.dtype))
                base.weight.add_(change)
    elif weights == LAYERS:
        prefix, layers = language_layers(model)
        own = {f"{prefix}.{name}" for name, _ in layers.named_parameters()}
        if set(saved) != own:
            raise ValueError("The saved weights are not those of this model's layers.")
        with torch.no_grad():
            for name, parameter in layers.named_parameters():
                parameter.copy_(saved[f"{prefix}.{name}"].to(parameter.device, parameter.dtype))
    else:
        raise ValueError(f"The weights to train are {weights!r}, and they have to be adapters or layers.")


# Read one round's saved change from its file.
# scripts/run_loop.py hands it to merge().
def load_round(path: Path) -> dict[str, torch.Tensor]:
    return load_file(str(path))


# Give the model's log-probability of an answer after a prompt: the sum, over the answer's tokens, of the
# log-probability of each token after everything before it. The answer's last token is the stop token when the
# answer ended by itself, so ending there counts too. One sequence goes through the model alone, with no padding.
# before_training() and train() call it for the preferred and the rejected answer of every pair.
def log_probability(model, prompt_ids: list[int], answer_ids: list[int]) -> torch.Tensor:
    if not prompt_ids or not answer_ids:
        raise ValueError("A pair needs a prompt and an answer of at least one token each.")
    input_ids = torch.tensor([prompt_ids + answer_ids], device=next(model.parameters()).device)
    logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False).logits[0]
    # The logits at a place are for the token after it, so the answer's tokens are read one place earlier.
    predicting = logits[len(prompt_ids) - 1: -1].float()
    chosen = torch.log_softmax(predicting, dim=-1).gather(1, input_ids[0, len(prompt_ids):, None])
    return chosen.sum()


# Give, for every pair, the log-probabilities of its two answers under the model as it is before the round's
# training. They are the fixed side of the loss.
# train() calls it once, before any weight changes.
def before_training(model, pairs: list[dict]) -> list[tuple[float, float]]:
    with torch.no_grad():
        return [(log_probability(model, pair["prompt_token_ids"], pair["preferred_token_ids"]).item(),
                 log_probability(model, pair["prompt_token_ids"], pair["rejected_token_ids"]).item())
                for pair in pairs]


# Give the loss of one pair and the margin it is computed from: how much more the model moved toward the
# preferred answer than toward the rejected one, in log-probability, since before the round's training.
# train() calls it for every pair of every pass.
def pair_loss(model, pair: dict, before: tuple[float, float]) -> tuple[torch.Tensor, torch.Tensor]:
    preferred = log_probability(model, pair["prompt_token_ids"], pair["preferred_token_ids"])
    rejected = log_probability(model, pair["prompt_token_ids"], pair["rejected_token_ids"])
    margin = (preferred - before[0]) - (rejected - before[1])
    return -torch.nn.functional.logsigmoid(TRAINING["beta"] * margin), margin


# Train a model for one round on its pairs, in place, and return the round's change with a record of the training.
# The change is what save_round() writes and merge() reads: the adapters' matrices, or the layers' weights. When
# this returns, the change is already in the model's weights and the model has no adapters and is in the state
# for writing. The record has the mean loss and the mean margin of every step, and the time and memory it took.
# scripts/run_loop.py calls it once for every round of a job.
def train(model, pairs: list[dict], seed: int, weights: str) -> tuple[dict[str, torch.Tensor], dict]:
    if not pairs:
        raise ValueError("A round needs at least one pair to train on.")
    if weights not in (ADAPTERS, LAYERS):
        raise ValueError(f"The weights to train are {weights!r}, and they have to be adapters or layers.")
    start = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = before_training(model, pairs)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapters: dict[str, AdaptedLinear] = {}
    if weights == ADAPTERS:
        adapters = add_adapters(model, seed)
        trained = [parameter for adapter in adapters.values() for parameter in (adapter.down, adapter.up)]
    else:
        trained = list(language_layers(model)[1].parameters())
    for parameter in trained:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(trained, lr=TRAINING["learning_rate"][weights], weight_decay=0.0)
    order = torch.Generator().manual_seed(seed)
    steps = []
    for _ in range(TRAINING["passes"]):
        shuffled = torch.randperm(len(pairs), generator=order).tolist()
        for first in range(0, len(shuffled), TRAINING["pairs_per_step"]):
            batch = shuffled[first: first + TRAINING["pairs_per_step"]]
            optimizer.zero_grad(set_to_none=True)
            losses, margins = [], []
            # One pair goes through the model at a time, and the gradients of a step's pairs add up before the
            # weights change. So a step is over pairs_per_step pairs, and the memory is that of one pair.
            for number in batch:
                loss, margin = pair_loss(model, pairs[number], before[number])
                (loss / len(batch)).backward()
                losses.append(loss.item())
                margins.append(margin.item())
            if not all(math.isfinite(loss) for loss in losses):
                raise ValueError("A pair's loss is not a finite number, so the training stopped before the step.")
            optimizer.step()
            steps.append({"pairs": len(batch), "loss": sum(losses) / len(losses),
                          "margin": sum(margins) / len(margins),
                          "share_toward_preferred": sum(margin > 0 for margin in margins) / len(margins)})
    optimizer.zero_grad(set_to_none=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if adapters:
        change = {f"{name}.{part}": getattr(adapter, part).detach().float().cpu().contiguous()
                  for name, adapter in adapters.items() for part in ("up", "down")}
        remove_adapters(model, adapters)
        merge(model, change, weights)
    else:
        prefix, layers = language_layers(model)
        change = {f"{prefix}.{name}": parameter.detach().cpu().contiguous() for name, parameter in layers.named_parameters()}
    record = {"weights": weights, "learning_rate": TRAINING["learning_rate"][weights], "pairs": len(pairs), "steps": steps, "seconds": round(time.monotonic() - start, 1),
              "trained_numbers": sum(parameter.numel() for parameter in trained),
              "peak_memory_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None)}
    return change, record


# Write one round's change to a file, under a temporary name until the file is complete.
# scripts/run_loop.py calls it after train(), so a job that starts again finds the round or finds nothing.
def save_round(path: Path, change: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    save_file(change, str(partial))
    partial.rename(path)
