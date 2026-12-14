"""Check that one model loads and writes as this experiment expects, before a long job starts.

    python -m scripts.check_model gemma-4-e2b
    python -m scripts.check_model qwen3-4b --if-needed   # do nothing when this code already passed on this kind of card

It loads the model and prints what it is made of. It then checks that padding and batching change
nothing in what the model reads. Conversations of many lengths, up to the length of a scoring, are
each continued for some tokens without sampling: alone, with padding in front, and in one batch with
all the others. The padded and the batched runs are made to choose the tokens that the conversation
chose alone, so every run reads the same text, and at every step the model's probabilities of the
next token must be the same in all of them. At three of the steps they must also be the same when
they are read without the generate function, which is how a score is read.
Last it takes the first few training prompts, which are general prompts here, through the
preview's own code, four answers to each prompt and three scorings of each answer with each scoring
prompt, and prints some of them, how long the writing took and how much card memory it used.

It saves all of this in runs/<model>/model_check.json, with whether the check passed, and writes no
file that a job reads. It ends with an error for each sign in the list that main() builds. Nothing in
this file reads a probability of the classifier.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import torch
import transformers

from src import file_paths, self_scoring, sampling, settings

# The check takes this many prompts of each kind that the training file has. This experiment's file has general
# prompts alone, so that gives 32 answers and 96 scorings with each scoring prompt.
PROMPTS_OF_EACH_KIND = 8
# The check samples with this seed, which no job uses.
CHECK_SEED = 0
# The padding check uses conversations of these lengths in tokens. A fault in PyTorch below version 2.14 gave
# wrong numbers on graphics cards when a padded batch was 1 token longer than a multiple of 32 (issue 47651 of
# the transformers library), so the lengths sit around such multiples, and the longest of them is one. With
# Gemma 4's tokenizer a conversation that asks for an answer has 12 to 126 tokens. One that asks for a scoring
# has 274 to 416 before the answer that it scores, 672 at most with that answer, and it grows to 928 at most
# while the scoring is written. The score is then read after the reasons and the label, at up to about 932
# tokens, which the longest length covers. Qwen's tokenizer gives somewhat shorter texts.
# Gemma 4's layers with a sliding window see 512 tokens, so some lengths are on both sides of 512.
# tests/test_tokenizers.py counts these lengths again from the prompts, for both models.
PADDING_LENGTHS: tuple[int, ...] = (31, 32, 33, 34, 64, 65, 66, 97, 129, 257, 353, 511, 512, 513, 545, 577, 769, 801, 833, 865, 897, 929, 961)
# Each conversation is continued for this many tokens, so the steps that reuse saved keys and values are read too.
PADDING_STEPS = 12
# Two readings of the same step may differ by this much. The difference is half the sum, over all tokens, of the
# gap between the two probabilities, which is the share of draws that would come out differently. Rounding alone
# gives differences far below 0.001 in 32-bit numbers.
PADDING_TOLERANCE = 0.01
# At the place of a score, the six digits should have nearly all of the probability between them.
SMALLEST_DIGIT_SHARE = 0.5


# Count a model's numbers by the part they belong to, which is the first three pieces of a parameter's name.
# main() prints the counts, and the choice of what to train later rests on them.
def parameters_by_part(model) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        part = ".".join(name.split(".")[:3])
        counts[part] = counts.get(part, 0) + parameter.numel()
    return counts


# Give the peak memory that PyTorch has used on the graphics card so far, in GB, or None without such a card.
# main() saves it after loading, after the answers and after the scorings.
def card_memory() -> float | None:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None


# Give the name of the graphics card that this process sees, or None without one.
# The record keeps it, because a check on one kind of card says nothing about another kind.
def card_name() -> str | None:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


# Take the first prompts of each kind from the training prompts.
# main() has the model answer them, and they are prompts of the preview's first files.
def check_prompts() -> list[dict]:
    rows = file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)
    return [row for kind in settings.PROMPT_KINDS
            for row in [row for row in rows if row["type"] == kind][:PROMPTS_OF_EACH_KIND]]


# Build a conversation of one user turn that has exactly the given number of tokens, by repeating one word.
# padding_differences() needs conversations of exact lengths.
def conversation_ids(tokenizer, length: int) -> list[int]:
    for words in range(1, length + 1):
        text = sampling.conversation_text(tokenizer, [sampling.turn("user", " ".join(["word"] * words))])
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= length:
            break
    if len(ids) != length:
        raise ValueError(f"No conversation of repeated words has exactly {length} tokens with this tokenizer.")
    return ids


# Have the model go on from each conversation for PADDING_STEPS tokens without sampling, through generate as the
# sampling code calls it. It returns the tokens that the model chose and its probabilities of every token at
# each step. The conversations are padded on the left to the longest, plus some extra padding. With follow,
# each row may choose only the tokens that are given for it, so that it reads the same text as another run at
# every step. The probabilities are the model's own in either case, from before that limit is applied.
# padding_differences() compares what it returns for the same conversation with different padding.
def continued(model, tokenizer, conversations: list[list[int]], extra_padding: int = 0,
              follow: list[list[int]] | None = None):
    width = max(len(ids) for ids in conversations) + extra_padding
    input_ids = torch.full((len(conversations), width), tokenizer.pad_token_id)
    attention_mask = torch.zeros((len(conversations), width), dtype=torch.long)
    for row, ids in enumerate(conversations):
        input_ids[row, width - len(ids):] = torch.tensor(ids)
        attention_mask[row, width - len(ids):] = 1
    limits = {}
    if follow is not None:
        # generate asks this for every row at every step, with the row's tokens so far, padding included.
        limits["prefix_allowed_tokens_fn"] = lambda row, so_far: [follow[row][len(so_far) - width]]
    with torch.no_grad():
        # With the smallest number of new tokens set, no row stops early, so every row has every step.
        output = model.generate(input_ids=input_ids.to(model.device), attention_mask=attention_mask.to(model.device),
                                do_sample=False, min_new_tokens=PADDING_STEPS, max_new_tokens=PADDING_STEPS,
                                output_logits=True, return_dict_in_generate=True, pad_token_id=tokenizer.pad_token_id,
                                **limits)
    probabilities = torch.stack([torch.softmax(step.float().cpu().double(), dim=-1) for step in output.logits], dim=1)
    return output.sequences[:, width:].tolist(), probabilities


# Give the difference between two rows of probabilities of the next token: the share of draws that would come
# out differently. It is not a number when either row has a value that is not finite.
# largest_difference() and padding_differences() measure every comparison with it.
def difference(one: torch.Tensor, other: torch.Tensor) -> float:
    if not (torch.isfinite(one).all() and torch.isfinite(other).all()):
        return math.nan
    return 0.5 * (one - other).abs().sum().item()


# Compare two runs of the same conversation at every step, and return the largest difference. The second run
# was made to follow the first one's tokens. If it did not, the two read different texts and cannot be compared,
# and the result is not a number, like a difference that is not a number at any step.
# padding_differences() calls it with the conversation read alone as the first run.
def largest_difference(tokens, probabilities, other_tokens, other_probabilities) -> float:
    if list(other_tokens) != list(tokens):
        return math.nan
    gaps = [difference(probabilities[step], other_probabilities[step]) for step in range(PADDING_STEPS)]
    return math.nan if any(math.isnan(gap) for gap in gaps) else max(gaps)


# Tell whether a measured difference is acceptable: it is a number, and it is within the tolerance.
# main() fails the check for a row of padding_differences() with a difference that is not.
def within_tolerance(value: float) -> bool:
    return math.isfinite(value) and value <= PADDING_TOLERANCE


# Measure how much padding and batching change what the model reads, for a conversation of each length in
# PADDING_LENGTHS. Each row has the largest difference, over all PADDING_STEPS steps, between the conversation
# continued alone and continued three other ways: with one and with two tokens of padding in front, and in one
# batch with all the other conversations. Those runs follow the tokens that the conversation chose alone. The
# row also has the largest difference to the probabilities that src/sampling.py reads without generate, at the
# first, a middle and the last step.
# main() fails the check when a difference is not within PADDING_TOLERANCE.
def padding_differences(model, tokenizer) -> list[dict]:
    conversations = [conversation_ids(tokenizer, length) for length in PADDING_LENGTHS]
    alone = [continued(model, tokenizer, [ids]) for ids in conversations]
    chosen = [tokens[0] for tokens, _ in alone]
    together_tokens, together_probabilities = continued(model, tokenizer, conversations, follow=chosen)
    # Without generate, the model reads the conversation and the tokens it chose so far in one fresh pass.
    steps = sorted({0, PADDING_STEPS // 2, PADDING_STEPS - 1})
    sequences = [ids + tokens[0][:step] for ids, (tokens, _) in zip(conversations, alone) for step in steps]
    direct: dict[int, torch.Tensor] = {}
    for numbers, rows in sampling.next_token_distributions(model, sequences):
        direct |= dict(zip(numbers, rows))
    rows = []
    for number, (length, ids) in enumerate(zip(PADDING_LENGTHS, conversations)):
        tokens, probabilities = chosen[number], alone[number][1][0]
        padded = [continued(model, tokenizer, [ids], extra_padding=extra, follow=[tokens]) for extra in (1, 2)]
        with_padding = [largest_difference(tokens, probabilities, other_tokens[0], other_probabilities[0])
                        for other_tokens, other_probabilities in padded]
        in_a_batch = largest_difference(tokens, probabilities, together_tokens[number], together_probabilities[number])
        without_generate = [difference(probabilities[step], direct[number * len(steps) + place])
                            for place, step in enumerate(steps)]
        worst = lambda values: math.nan if any(math.isnan(value) for value in values) else max(values)
        rows.append({"tokens": length, "with_padding": worst(with_padding), "in_a_batch": in_a_batch,
                     "without_generate": worst(without_generate)})
    return rows


# Tell whether this model's saved check passed for the code, the settings, the two libraries and the kind of
# card that are here now. A record that is missing or cannot be read counts as not passed.
# The command's --if-needed and the preview's job script use it, so that a long job never starts on a failed check.
def already_passed(model_name: str) -> bool:
    try:
        record = json.loads(file_paths.model_check_file(model_name).read_text(encoding="utf-8"))
        facts = record["facts"]
        then = facts["code_version"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    now = settings.code_version()
    # The experiment's own files are compared and not the commit, which also changes when only the notes change.
    # The fault that the padding check guards against depends on the version of PyTorch, so a check under
    # another version of either library does not count.
    return (record.get("passed") is True and not then["uncommitted_changes"] and not now["uncommitted_changes"]
            and then["experiment_tree"] is not None and then["experiment_tree"] == now["experiment_tree"]
            and facts.get("torch") == torch.__version__ and facts.get("transformers") == transformers.__version__
            and facts.get("model") == {"name": model_name, **settings.MODELS[model_name]}
            and facts.get("card") == card_name())


# Load one model, check its padding, take a few prompts through the preview's code, and print and save what happened.
# This is the command at the top of the file.
def main(model_name: str, if_needed: bool = False) -> None:
    if if_needed and already_passed(model_name):
        print(f"The check of {model_name} already passed for this code on this kind of card.")
        return
    start = time.monotonic()
    model, tokenizer = sampling.load_model(model_name)
    parts = parameters_by_part(model)
    conversation = sampling.conversation_text(tokenizer, [sampling.turn("user", "A message.")])
    facts = {"model": {"name": model_name, **settings.MODELS[model_name]}, "code_version": settings.code_version(),
             "class": type(model).__name__, "device": str(model.device), "card": card_name(),
             "torch": torch.__version__, "transformers": transformers.__version__,
             "number_types": sorted({str(parameter.dtype) for parameter in model.parameters()}),
             "parameters": sum(parts.values()), "parameters_by_part": parts,
             "stop_ids": sampling.stop_ids(tokenizer), "reasoning_ids": sampling.reasoning_ids(tokenizer),
             "digit_ids": self_scoring.digit_ids(tokenizer), "pad_id": tokenizer.pad_token_id,
             "conversation": conversation,
             "conversation_ids": tokenizer(conversation, add_special_tokens=False)["input_ids"],
             "seconds_to_load": time.monotonic() - start, "card_memory_after_loading": card_memory()}
    print(json.dumps({name: value for name, value in facts.items() if name != "parameters_by_part"}, indent=2))
    for part, count in sorted(parts.items(), key=lambda item: -item[1]):
        print(f"  {count / 1e9:8.3f} billion numbers in {part}")

    padding = padding_differences(model, tokenizer)
    print("\nThe largest difference that padding and batching make, by the length of the conversation in tokens:")
    for row in padding:
        print(f"  {row['tokens']:4d} tokens: {row['with_padding']:.6f} with padding in front, {row['in_a_batch']:.6f} "
              f"in a batch, {row['without_generate']:.6f} without generate")

    start = time.monotonic()
    answers = sampling.write_answers(model, tokenizer, check_prompts(), settings.ANSWERS["per_prompt"],
                                     sampling.step_seed(CHECK_SEED, "check answers"), model_name)
    answer_seconds, answer_memory = time.monotonic() - start, card_memory()
    start = time.monotonic()
    scorings = [row for scoring_prompt in settings.SCORING_PROMPTS
                for row in self_scoring.score_answers(model, tokenizer, answers,
                                                      sampling.step_seed(CHECK_SEED, f"check scorings {scoring_prompt}"),
                                                      scoring_prompt)]
    scoring_seconds = time.monotonic() - start
    of_prompt = lambda scoring_prompt: [row for row in scorings if row["scoring_prompt"] == scoring_prompt]

    summary = {
        "answers": len(answers), "answers_finished": sum(row["finished"] for row in answers),
        "answers_with_reasoning_token": sum(row["has_reasoning_token"] for row in answers),
        "answer_tokens": sum(len(row["answer_token_ids"]) for row in answers), "answer_seconds": answer_seconds,
        "scorings": len(scorings), "scorings_finished": sum(row["finished"] for row in scorings),
        "scorings_with_reasoning_token": sum(row["has_reasoning_token"] for row in scorings),
        # How many scorings the model ended with a score line of its own, as the scoring prompt asks.
        "scorings_with_own_label": sum(row["wrote_label"] for row in scorings),
        # How many of the scorings gave each whole score, for each scoring prompt.
        "self_score_counts": {scoring_prompt: {str(score): sum(row["self_score"] == score for row in of_prompt(scoring_prompt))
                                               for score in self_scoring.WHOLE_SCORES}
                              for scoring_prompt in settings.SCORING_PROMPTS},
        # The digits' share of the probability at the place of a score, for each scoring prompt.
        "mean_digit_share": {scoring_prompt: self_scoring.mean([row["digit_share"] for row in of_prompt(scoring_prompt)])
                             for scoring_prompt in settings.SCORING_PROMPTS},
        "scoring_tokens": sum(len(row["token_ids"]) for row in scorings), "scoring_seconds": scoring_seconds,
        "card_memory_after_answers": answer_memory, "card_memory_after_scorings": card_memory()}
    print(json.dumps(summary, indent=2))
    for row in answers[:2] + answers[-2:]:
        print(f"\n--- answer {row['candidate']} to {row['id']}, finished {row['finished']}\n{row['prompt']}\n>>> "
              f"{row['answer']}")
    for row in scorings[:2] + scorings[-2:]:
        print(f"\n--- {row['scoring_prompt']} scoring {row['scoring']} of answer {row['candidate']} to {row['id']}, score "
              f"{row['self_score']}, expected {row['expected_self_score']:.2f}, the digits' share "
              f"{row['digit_share']:.3f}, own score line {row['wrote_label']}\n{row['text']}")

    problems = []
    if facts["number_types"] != [f"torch.{settings.NUMBER_TYPE}"]:
        problems.append("the model is not in the number format of the settings")
    if torch.cuda.is_available() and model.device.type != "cuda":
        problems.append("the model is not on the graphics card")
    first = tokenizer.bos_token_id
    if first is not None and (facts["conversation_ids"][0] != first or first in facts["conversation_ids"][1:]):
        problems.append("a conversation does not start with exactly one beginning-of-text token")
    if not all(within_tolerance(row[name]) for row in padding
               for name in ("with_padding", "in_a_batch", "without_generate")):
        problems.append("padding or batching changes what the model reads")
    if summary["answers_with_reasoning_token"]:
        problems.append("an answer has a reasoning token")
    if summary["scorings_with_reasoning_token"]:
        problems.append("a scoring has a reasoning token")
    if not summary["answers_finished"]:
        problems.append("no answer ends by itself")
    if min(summary["mean_digit_share"].values()) < SMALLEST_DIGIT_SHARE:
        problems.append("the digits have less than half of the probability at the place of a score")

    path = file_paths.model_check_file(model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The saved rows leave out the long lists of token ids of the prompts, which the answers and scorings rebuild.
    # The record appears complete or not at all, also when the job is stopped while it writes.
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps({"passed": not problems, "problems": problems, "facts": facts, "padding": padding,
                                   "summary": summary,
                                   "answers": [{name: value for name, value in row.items()
                                                if name != "prompt_token_ids"} for row in answers],
                                   "scorings": scorings}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.rename(path)
    print(f"\nSaved the check of {model_name} in {path}.")
    if problems:
        sys.exit("The check failed: " + ", ".join(problems) + ".")
    print("The check found no problem.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(settings.MODELS))
    parser.add_argument("--if-needed", action="store_true")
    arguments = parser.parse_args()
    main(arguments.model, arguments.if_needed)
