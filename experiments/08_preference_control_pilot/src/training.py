"""Train a model toward one of two of its own answers to a prompt and away from the other.

One round of the loop trains on pairs. A pair is a prompt with two of the model's own answers to it: the one it is
trained toward, called preferred here, and the one it is trained away from, called rejected. Which of the two
answers is which is decided before this file is reached, by the job's arm, and this file treats every pair alike.
The training step is direct preference optimization (Rafailov and others, arXiv 2305.18290). Its loss for one pair is

    -log sigmoid(beta * ((log p(preferred) - log p_before(preferred)) - (log p(rejected) - log p_before(rejected))))

where p is the model that is being trained and p_before is the same model before the round's training. So the
loss falls as the model makes its preferred answer more likely and its rejected answer less likely than it did
before, and beta says how much a given change counts.

The weights that are trained are low-rank adapters (LoRA), made and merged by the PEFT library. Every weight of
the model stays as it is while a round trains. Each linear map of the layers' attention and of the layers between
attention gets two small matrices beside it, whose product is added to the map. After the round the library adds
the product into the model's weights, so the model that writes the next round's answers is an ordinary model again.
Experiment 7 wrote these adapters by hand. tests/test_training.py checks that the library's training is the same
computation, step for step.

Nothing in this file reads a probability of the classifier.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from src import settings

TRAINING = settings.TRAINING


# Give the language model's layers, which both stand-in classes and the real model keep under different names.
# trained_maps() finds the maps that get an adapter through it.
def language_layers(model) -> tuple[str, torch.nn.Module]:
    for name in ("model.language_model.layers", "model.layers"):
        try:
            return name, model.get_submodule(name)
        except AttributeError:
            continue
    raise ValueError("This model has no language layers under a name that the training knows.")


# List the linear maps that get an adapter: those of the layers' attention and of the layers between attention,
# by the names in the settings. Each comes with its full name in the model.
# adapter_settings() hands the library these full names, so that no map outside the language layers gets an adapter.
def trained_maps(model) -> list[tuple[str, torch.nn.Linear]]:
    prefix, layers = language_layers(model)
    maps = [(f"{prefix}.{name}", module) for name, module in layers.named_modules()
            if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in TRAINING["lora_maps"]]
    if not maps:
        raise ValueError("No linear map of the layers has one of the names in training.lora_maps.")
    return maps


# Give the library's settings for a model's adapters: the rank, the scale as alpha, no dropout, no trained bias,
# and the full names of the maps. With the library's own start, a fresh adapter's second matrix is zero, so a
# fresh adapter changes nothing. The product is multiplied by alpha / rank before it is added to a map.
# with_adapters() makes the adapters from it.
def adapter_settings(model) -> LoraConfig:
    return LoraConfig(r=TRAINING["lora_rank"], lora_alpha=TRAINING["lora_alpha"], lora_dropout=TRAINING["lora_dropout"],
                      bias="none", target_modules=[name for name, _ in trained_maps(model)], init_lora_weights=True)


# Put the library's adapters beside a model's maps and return the library's wrapper around the model. The
# adapters' first matrices are drawn on the processor from the seed, so a round starts the same on any device.
# The library draws them from torch's shared generator, whose state is put back afterwards.
# train() calls it before a round, and merge() before it adds a saved round.
def with_adapters(model, seed: int):
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        return get_peft_model(model, adapter_settings(model))
    finally:
        torch.random.set_rng_state(state)


# Add one round's saved adapters into a model's weights, and leave the model with no adapters.
# scripts/run_loop.py calls it for every finished round when a job starts again, in the order of the rounds, so a
# model can be rebuilt from the starting model and the saved rounds.
def merge(model, saved: dict[str, torch.Tensor]) -> None:
    adapted = with_adapters(model, seed=0)
    wanted = set(get_peft_model_state_dict(adapted))
    if set(saved) != wanted:
        adapted.unload()
        raise ValueError("The saved adapters are not for the maps that the settings name in this model.")
    set_peft_model_state_dict(adapted, {name: tensor.to(next(model.parameters()).device) for name, tensor in saved.items()})
    adapted.merge_and_unload()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


# Read one round's saved adapters from their file.
# scripts/run_loop.py hands them to merge().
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


# Train a model for one round on its pairs, in place, and return the round's adapters with a record of the training.
# The adapters are what save_round() writes and merge() reads. When this returns, they are already added into the
# model's weights, and the model has no adapters and is in the state for writing. The record has the mean loss and
# the mean margin of every step, and the time and memory it took.
# scripts/run_loop.py calls it once for every round of a job.
def train(model, pairs: list[dict], seed: int) -> tuple[dict[str, torch.Tensor], dict]:
    if not pairs:
        raise ValueError("A round needs at least one pair to train on.")
    start = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = before_training(model, pairs)
    adapted = with_adapters(model, seed)
    trained = [parameter for parameter in adapted.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=TRAINING["learning_rate"], weight_decay=0.0)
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
                loss, margin = pair_loss(adapted, pairs[number], before[number])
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
    change = {name: tensor.detach().float().cpu().contiguous() for name, tensor in get_peft_model_state_dict(adapted).items()}
    trained_numbers = sum(parameter.numel() for parameter in trained)
    adapted.merge_and_unload()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    record = {"learning_rate": TRAINING["learning_rate"], "pairs": len(pairs), "steps": steps,
              "seconds": round(time.monotonic() - start, 1), "trained_numbers": trained_numbers,
              "peak_memory_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None)}
    return change, record


# Write one round's adapters to a file, under a temporary name until the file is complete.
# scripts/run_loop.py calls it after train(), so a job that starts again finds the round or finds nothing.
def save_round(path: Path, change: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    save_file(change, str(partial))
    partial.rename(path)
