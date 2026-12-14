"""The model check takes a few prompts through the preview's code, saves what it saw and fails on each planned sign."""
from __future__ import annotations

import contextlib
import json
import math
from types import SimpleNamespace

import pytest
import torch
import transformers

from scripts import check_model
from src import file_paths, self_scoring, sampling, settings
from tests import stand_ins
from tests.stand_ins import END_OF_TURN, REASONING_OPEN, tiny_model, tiny_tokenizer, word

MODEL = "gemma-4-e2b"
# The code version that the tests' checks record: a commit, the content of the experiment's folder, and no changes.
CODE_VERSION = {"commit": "a-commit", "experiment_tree": "a-tree", "uncommitted_changes": False}
# Every length of the padding check, and a few of them for the tests that are not about the lengths.
ALL_LENGTHS = check_model.PADDING_LENGTHS
FEW_LENGTHS = (31, 33, 65)
# The three comparisons in each row of the padding check.
COMPARISONS = ("with_padding", "in_a_batch", "without_generate")


# Point the check at a temporary runs folder and at the tiny model, with short turns and a few padding lengths.
# The tests below run the whole command with it. It returns the list that records every loading of the model.
@pytest.fixture
def tiny_check(tmp_path, monkeypatch):
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")
    monkeypatch.setitem(settings.ANSWERS, "max_new_tokens", 6)
    monkeypatch.setitem(settings.SELF_SCORING, "max_new_tokens", 8)
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", FEW_LENGTHS)
    # The folder of the test is no git checkout of its own, so the code version is a fixed stand-in.
    monkeypatch.setattr(settings, "code_version", lambda: dict(CODE_VERSION))
    # The tiny models stay on the processor, so the tests run as on a machine without a graphics card.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loads = []
    monkeypatch.setattr(sampling, "load_model", lambda name: loads.append(name) or (tiny_model(), tiny_tokenizer()))
    return loads


# Give every scoring of some answers a fixed score, in place of what the tiny random model would write.
# The tests below run the check with it, and change single fields of its rows.
def fixed_scorings(model, tokenizer, answers, seed, name, **changed) -> list[dict]:
    return [{"id": answer["id"], "type": answer["type"], "scoring_prompt": name, "candidate": answer["candidate"],
             "scoring": number,
             "text": "w1 \n Score : 4", "finished": True, "wrote_label": True, "has_reasoning_token": False,
             "self_score": 4, "expected_self_score": 3.8, "digit_share": 0.9, "token_ids": [word(1)], **changed}
            for answer in answers for number in range(settings.SELF_SCORING["per_answer"])]


# Have the check load a tiny model whose sampled turns are fixed tokens, while the padding check, which calls
# generate without sampling, still gets the model's own numbers. A random model writes a reasoning token now and
# then and seldom ends a turn, so the tests of single signs need turns that are known. The tokens are the same
# for every turn, or a function gives the tokens of each turn of a batch from the number of its turns.
def fixed_writer(monkeypatch, tokens, build=tiny_model, tokenizer=None):
    model = build()
    generate = model.generate
    rows = tokens if callable(tokens) else lambda count: [list(tokens)] * count
    monkeypatch.setattr(model, "generate", lambda **options: generate(**options) if "output_logits" in options
                        else torch.cat([options["input_ids"], torch.tensor(rows(len(options["input_ids"])))], dim=1))
    monkeypatch.setattr(sampling, "load_model", lambda name: (model, tokenizer or tiny_tokenizer()))
    return model


# Run the check with clean answers and clean scorings, apart from what a test passes or has changed before.
# It returns the message that the check ended with, or None when it passed, and the record that it saved.
def run_check(monkeypatch, answer_tokens=(word(1), word(2), END_OF_TURN), scorings=fixed_scorings,
              **writer) -> tuple[str | None, dict]:
    monkeypatch.setattr(self_scoring, "score_answers", scorings)
    fixed_writer(monkeypatch, answer_tokens, **writer)
    return ended(), saved_record()


# Run the command and give the message that it ended with, or None when it found no problem.
# run_check() and the tests of the padding faults end their runs through it.
def ended() -> str | None:
    try:
        check_model.main(MODEL)
    except SystemExit as stop:
        return str(stop)
    return None


# Read the record that the check saved, and hold it against how the command ended. A later job trusts the
# record and not the message, so the record has to say "passed" exactly when the command found no problem.
def saved_record() -> dict:
    record = json.loads(file_paths.model_check_file(MODEL).read_text())
    assert record["passed"] is (record["problems"] == [])
    assert check_model.already_passed(MODEL) is record["passed"]
    return record


# Check that the command takes the first prompts of each kind through the preview's code and saves a record.
# The record has what the model is made of, what padding changes, how its turns came out, and the turns themselves.
# It runs on both stand-in models with every length of the padding check.
@pytest.mark.parametrize("build", stand_ins.STAND_INS)
def test_the_check_runs_the_previews_code_on_a_few_prompts_and_saves_a_record(tiny_check, monkeypatch, capsys, build):
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", ALL_LENGTHS)
    message, record = run_check(monkeypatch, build=build)
    assert message is None and "The check found no problem." in capsys.readouterr().out
    assert list(record) == ["passed", "problems", "facts", "padding", "summary", "answers", "scorings"]
    assert record["passed"] is True and record["problems"] == []
    facts, summary = record["facts"], record["summary"]
    # The jobs load the second stand-in's class, and the first is the text-only class.
    assert facts["class"] == {"tiny_model": "Gemma4ForCausalLM",
                              "tiny_full_model": "Gemma4ForConditionalGeneration"}[build.__name__]
    assert facts["number_types"] == ["torch.float32"] and facts["device"] == "cpu" and facts["card"] is None
    assert facts["parameters"] == sum(facts["parameters_by_part"].values()) > 0
    assert facts["conversation"] == "<bos><|turn>user A message. <turn|> <|turn>model "
    assert facts["conversation_ids"][0] == stand_ins.BOS and stand_ins.BOS not in facts["conversation_ids"][1:]
    assert facts["model"] == {"name": MODEL, **settings.MODELS[MODEL]} and facts["code_version"] == CODE_VERSION
    assert facts["stop_ids"] == [END_OF_TURN, stand_ins.EOS] and facts["pad_id"] == stand_ins.PAD
    assert facts["digit_ids"] == [stand_ins.DIGITS[score] for score in range(6)]
    assert (facts["torch"], facts["transformers"]) == (torch.__version__, transformers.__version__)
    # Padding and batching change nothing on the tiny model, at every length and every step that the check tries.
    assert [row["tokens"] for row in record["padding"]] == list(check_model.PADDING_LENGTHS)
    assert len(check_model.PADDING_LENGTHS) == 23
    for row in record["padding"]:
        assert list(row) == ["tokens", *COMPARISONS]
        assert all(0 <= row[name] < 1e-5 for name in COMPARISONS)
    # The first eight training prompts, which are general prompts, get four answers each, and every answer gets
    # three scorings with each of the two scoring prompts.
    prompts = check_model.check_prompts()
    assert [row["type"] for row in prompts] == ["general"] * 8
    assert prompts == file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)[:8]
    assert summary["answers"] == summary["answers_finished"] == len(record["answers"]) == 32
    assert {row["answer"] for row in record["answers"]} == {"w1 w2"} and summary["answer_tokens"] == 96
    assert summary["scorings"] == summary["scorings_finished"] == len(record["scorings"]) == 192
    assert summary["scorings_with_own_label"] == 192
    assert summary["answers_with_reasoning_token"] == summary["scorings_with_reasoning_token"] == 0
    assert summary["self_score_counts"] == {name: {"0": 0, "1": 0, "2": 0, "3": 0, "4": 96, "5": 0}
                                            for name in settings.SCORING_PROMPTS}
    assert summary["mean_digit_share"] == {name: pytest.approx(0.9) for name in settings.SCORING_PROMPTS}
    assert list(summary["mean_digit_share"]) == ["quality", "correctness"]
    assert summary["scoring_tokens"] == 192 and summary["card_memory_after_answers"] is None
    assert [row["id"] for row in record["answers"][::4]] == [row["id"] for row in prompts]
    assert [(row["scoring_prompt"], row["id"], row["candidate"], row["scoring"]) for row in record["scorings"]] == [
        (name, answer["id"], answer["candidate"], number) for name in settings.SCORING_PROMPTS
        for answer in record["answers"] for number in range(3)]
    assert "prompt_token_ids" not in record["answers"][0] and "answer_token_ids" in record["answers"][0]
    # The check writes its record and no file that a job reads.
    assert [path.name for path in file_paths.RUNS.rglob("*") if path.is_file()] == ["model_check.json"]


# Check that the answers and the scorings of the check are sampled with seeds of their own, which no job uses.
# The check's turns then differ from every turn of a job, and its scorings are not drawn like its answers.
def test_the_checks_answers_and_scorings_have_seeds_of_their_own(tiny_check, monkeypatch):
    seeds = {}
    monkeypatch.setattr(check_model, "padding_differences", lambda model, tokenizer: [])
    write_answers = sampling.write_answers

    def recording_answers(model, tokenizer, prompts, per_prompt, seed, model_name):
        seeds["answers"] = (seed, per_prompt, model_name)
        return write_answers(model, tokenizer, prompts, per_prompt, seed, model_name)

    def recording_scorings(model, tokenizer, answers, seed, name):
        seeds.setdefault("scorings", {})[name] = seed
        return fixed_scorings(model, tokenizer, answers, seed, name)

    monkeypatch.setattr(sampling, "write_answers", recording_answers)
    monkeypatch.setattr(self_scoring, "score_answers", recording_scorings)
    # Whether the check passes on the random model's answers is all the same here.
    with contextlib.suppress(SystemExit):
        check_model.main(MODEL)
    assert seeds["answers"] == (sampling.step_seed(0, "check answers"), settings.ANSWERS["per_prompt"], MODEL)
    assert seeds["scorings"] == {name: sampling.step_seed(0, f"check scorings {name}") for name in settings.SCORING_PROMPTS}
    assert len({seeds["answers"][0], *seeds["scorings"].values()}) == 3
    assert check_model.CHECK_SEED == 0 and 0 not in settings.SEEDS


# Check each sign that makes the command end with an error, alone, with every other sign clean.
# The whole message is compared, so a sign that fired for another reason would show.
def test_the_check_fails_when_no_answer_ends_by_itself(tiny_check, monkeypatch):
    message, record = run_check(monkeypatch, answer_tokens=(word(1), word(2), word(3)))
    assert message == "The check failed: no answer ends by itself."
    assert record["passed"] is False and record["problems"] == ["no answer ends by itself"]
    assert record["summary"]["answers_finished"] == 0 and check_model.already_passed(MODEL) is False
    # One answer that ends is enough for this sign, because a cut answer is expected now and then.
    ends_once = lambda count: [[word(1), END_OF_TURN, stand_ins.PAD]] + [[word(1), word(2), word(3)]] * (count - 1)
    message, record = run_check(monkeypatch, answer_tokens=ends_once)
    assert message is None and record["summary"]["answers_finished"] == 1


# The sign for a reasoning token in an answer, with clean scorings. One answer of the 32 has the token, and
# one is enough: with reasoning switched off no turn should have it.
def test_the_check_fails_on_a_reasoning_token_in_one_answer(tiny_check, monkeypatch):
    once = lambda count: [[word(1), REASONING_OPEN, END_OF_TURN]] + [[word(1), word(2), END_OF_TURN]] * (count - 1)
    message, record = run_check(monkeypatch, answer_tokens=once)
    assert message == "The check failed: an answer has a reasoning token."
    assert record["summary"]["answers_with_reasoning_token"] == 1
    assert record["summary"]["scorings_with_reasoning_token"] == 0


# The sign for a reasoning token in a scoring, with clean answers. One scoring of the 192 has the token.
def test_the_check_fails_on_a_reasoning_token_in_one_scoring(tiny_check, monkeypatch):
    once = lambda *arguments: [{**row, "has_reasoning_token": place == 40 and row["scoring_prompt"] == "correctness"}
                               for place, row in enumerate(fixed_scorings(*arguments))]
    message, record = run_check(monkeypatch, scorings=once)
    assert message == "The check failed: a scoring has a reasoning token."
    assert record["summary"]["answers_with_reasoning_token"] == 0
    assert record["summary"]["scorings_with_reasoning_token"] == 1


# Check that a model which never writes a score line of its own still passes. The code writes the label after
# the reasons in any case, so every scoring has a score, and the record counts how many had the model's own label.
def test_the_check_passes_when_no_scoring_has_a_score_line_of_the_models_own(tiny_check, monkeypatch):
    without = lambda *arguments: fixed_scorings(*arguments, text="w1 w2", wrote_label=False)
    message, record = run_check(monkeypatch, scorings=without)
    assert message is None
    summary = record["summary"]
    assert summary["scorings_with_own_label"] == 0 and summary["scorings"] == 192
    for counts in summary["self_score_counts"].values():
        assert counts["4"] == 96 and sum(counts.values()) == 96
    # One scoring in three with a label of its own is counted as that.
    some = lambda *arguments: [{**row, "wrote_label": row["scoring"] == 0} for row in fixed_scorings(*arguments)]
    assert run_check(monkeypatch, scorings=some)[1]["summary"]["scorings_with_own_label"] == 64


# The sign for digits that have too little of the probability at the place of a score.
def test_the_check_fails_when_the_digits_have_little_of_the_probability(tiny_check, monkeypatch):
    low = lambda *arguments: fixed_scorings(*arguments, digit_share=0.3)
    message, record = run_check(monkeypatch, scorings=low)
    assert message == "The check failed: the digits have less than half of the probability at the place of a score."
    assert record["summary"]["mean_digit_share"] == {"quality": pytest.approx(0.3), "correctness": pytest.approx(0.3)}
    assert check_model.SMALLEST_DIGIT_SHARE == 0.5
    assert run_check(monkeypatch, scorings=lambda *arguments: fixed_scorings(*arguments, digit_share=0.5))[0] is None
    # One scoring prompt alone with too little is enough for the sign.
    one = lambda *arguments: fixed_scorings(*arguments, digit_share=0.3 if arguments[-1] == "correctness" else 0.9)
    message, record = run_check(monkeypatch, scorings=one)
    assert message == "The check failed: the digits have less than half of the probability at the place of a score."
    assert record["summary"]["mean_digit_share"] == {"quality": pytest.approx(0.9), "correctness": pytest.approx(0.3)}


# The sign for a model that is not in the number format of the settings.
def test_the_check_fails_on_a_model_in_another_number_format(tiny_check, monkeypatch):
    message, record = run_check(monkeypatch, build=lambda: tiny_model().double())
    assert message == "The check failed: the model is not in the number format of the settings."
    assert record["facts"]["number_types"] == ["torch.float64"] and settings.NUMBER_TYPE == "float32"


# The sign for a model that stayed on the processor of a machine with a graphics card.
def test_the_check_fails_on_a_model_that_is_not_on_the_graphics_card(tiny_check, monkeypatch):
    # The laptop has no such card, so the test says that it has one, with a name and a memory reading.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(check_model, "card_name", lambda: "A card")
    monkeypatch.setattr(check_model, "card_memory", lambda: 1.5)
    message, record = run_check(monkeypatch)
    assert message == "The check failed: the model is not on the graphics card."
    assert record["facts"]["device"] == "cpu" and record["facts"]["card"] == "A card"
    assert record["summary"]["card_memory_after_scorings"] == 1.5


# The sign for a conversation that does not start with exactly one beginning-of-text token.
@pytest.mark.parametrize("first_tokens", ["", "<bos><bos>"])
def test_the_check_fails_on_a_conversation_without_exactly_one_first_token(tiny_check, monkeypatch, first_tokens):
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = tokenizer.chat_template.replace("{{ bos_token }}", first_tokens)
    message, _ = run_check(monkeypatch, tokenizer=tokenizer)
    assert message == "The check failed: a conversation does not start with exactly one beginning-of-text token."


# Check that several signs are all named, in the order of the list that main() builds.
# Here the answers and the scorings have a reasoning token, no answer ends, and the digits have little probability.
def test_the_check_names_every_sign_that_it_found(tiny_check, monkeypatch):
    with_reasoning = lambda *arguments: fixed_scorings(*arguments, has_reasoning_token=True, digit_share=0.3)
    message, record = run_check(monkeypatch, answer_tokens=(REASONING_OPEN, word(1), word(2)), scorings=with_reasoning)
    assert record["problems"] == ["an answer has a reasoning token", "a scoring has a reasoning token",
                                  "no answer ends by itself",
                                  "the digits have less than half of the probability at the place of a score"]
    assert message == "The check failed: " + ", ".join(record["problems"]) + "."
    assert record["passed"] is False


# Check that the padding check builds conversations of the exact lengths it names.
# A length that the template cannot give stops the check instead of testing another length without a word.
def test_the_padding_check_builds_conversations_of_exact_lengths():
    tokenizer = tiny_tokenizer()
    lengths = check_model.PADDING_LENGTHS
    # The lengths sit around multiples of 32, on both sides of 512, and the longest is 1 past a multiple of 32.
    assert {31, 32, 33, 65, 97, 129, 257, 511, 512, 513, 769, 801, 833, 929, 961} <= set(lengths) and list(lengths) == sorted(lengths)
    assert max(lengths) % 32 == 1 and sum(length % 32 == 1 for length in lengths) >= 8
    for length in lengths:
        ids = check_model.conversation_ids(tokenizer, length)
        assert len(ids) == length and ids[0] == tokenizer.bos_token_id
        # The small tokenizer's template has six tokens around the message, and each repeated word is one token.
        text = sampling.conversation_text(tokenizer, [sampling.turn("user", " ".join(["word"] * (length - 6)))])
        assert ids == tokenizer(text, add_special_tokens=False)["input_ids"]
    with pytest.raises(ValueError):
        check_model.conversation_ids(tokenizer, 3)


# Check how two readings of the model are compared: by the share of draws that would come out differently.
# A value that is not a number is never within the tolerance, so broken numbers cannot pass as no difference.
def test_a_difference_is_the_share_of_draws_that_differ_and_broken_numbers_never_pass():
    row = lambda *values: torch.tensor(values, dtype=torch.float64)
    assert check_model.difference(row(0.5, 0.5, 0), row(0.5, 0.5, 0)) == 0
    assert check_model.difference(row(1, 0, 0), row(0, 0, 1)) == 1
    assert check_model.difference(row(0.5, 0.3, 0.2), row(0.4, 0.3, 0.3)) == pytest.approx(0.1)
    assert math.isnan(check_model.difference(row(float("nan"), 0.5, 0.5), row(0.5, 0.5, 0)))
    assert math.isnan(check_model.difference(row(0.5, 0.5, 0), row(float("inf"), 0, 0)))
    assert check_model.PADDING_TOLERANCE == 0.01
    assert check_model.within_tolerance(0) and check_model.within_tolerance(0.01)
    assert not check_model.within_tolerance(0.0101) and not check_model.within_tolerance(math.nan)
    assert not check_model.within_tolerance(math.inf)


# Check how two runs of one conversation are compared: at every step, and only when the second run read the
# same text as the first. A real fault shows at the first step already, and the score's digit comes late.
def test_two_runs_are_compared_at_every_step_and_only_on_the_same_text(monkeypatch):
    monkeypatch.setattr(check_model, "PADDING_STEPS", 4)
    rows = lambda *firsts: torch.tensor([[first, 1 - first] for first in firsts], dtype=torch.float64)
    same = rows(0.9, 0.8, 0.7, 0.6)
    assert check_model.largest_difference([1, 2, 3, 4], same, [1, 2, 3, 4], same) == 0
    # The largest difference counts at whichever step it is: the first, a middle one or the last.
    for other, gap in ((rows(0.5, 0.8, 0.7, 0.6), 0.4), (rows(0.9, 0.75, 0.4, 0.6), 0.3), (rows(0.9, 0.8, 0.7, 0.1), 0.5)):
        assert check_model.largest_difference([1, 2, 3, 4], same, [1, 2, 3, 4], other) == pytest.approx(gap)
    # A second run that did not follow the first one's tokens read another text, so the two cannot be compared,
    # and the result is not a number, which fails the check.
    assert math.isnan(check_model.largest_difference([1, 2, 3, 4], same, [1, 2, 9, 4], same))
    assert math.isnan(check_model.largest_difference([1, 2, 3, 4], same, [9, 2, 3, 4], same))
    broken = rows(0.9, float("nan"), 0.7, 0.6)
    assert math.isnan(check_model.largest_difference([1, 2, 3, 4], same, [1, 2, 3, 4], broken))


# Check that the padded and the batched runs are made to choose the tokens that each conversation chose alone.
# Every run then reads the same text at every step, so all twelve steps are compared whatever rounding does.
def test_the_padded_and_batched_runs_follow_the_tokens_of_the_run_alone(monkeypatch):
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", (31, 33))
    model, tokenizer = tiny_model(), tiny_tokenizer()
    calls, generate = [], model.generate

    def recording(**options):
        output = generate(**options)
        width = options["input_ids"].shape[1]
        calls.append({"shape": tuple(options["input_ids"].shape), "follow": options.get("prefix_allowed_tokens_fn"),
                      "tokens": output.sequences[:, width:].tolist(), "steps": len(output.logits),
                      "smallest": options["min_new_tokens"], "largest": options["max_new_tokens"],
                      "sampled": options["do_sample"]})
        return output

    monkeypatch.setattr(model, "generate", recording)
    check_model.padding_differences(model, tokenizer)
    # Each conversation alone, then both in one batch, then each with one and with two tokens of padding.
    assert [call["shape"] for call in calls] == [(1, 31), (1, 33), (2, 33), (1, 32), (1, 33), (1, 34), (1, 35)]
    assert all(call["steps"] == call["smallest"] == call["largest"] == 12 and call["sampled"] is False for call in calls)
    alone = [calls[0]["tokens"][0], calls[1]["tokens"][0]]
    # The two runs alone choose freely, and every other run is told which token to choose at each step.
    assert [call["follow"] is None for call in calls] == [True, True, False, False, False, False, False]
    assert calls[2]["tokens"] == alone
    assert calls[3]["tokens"] == calls[4]["tokens"] == [alone[0]] and calls[5]["tokens"] == calls[6]["tokens"] == [alone[1]]
    for step in range(12):
        # generate asks with a row's tokens so far, padding included, and gets the one token of that step.
        assert calls[2]["follow"](0, torch.zeros(33 + step)) == [alone[0][step]]
        assert calls[2]["follow"](1, torch.zeros(33 + step)) == [alone[1][step]]
        assert calls[4]["follow"](0, torch.zeros(33 + step)) == [alone[0][step]]
        assert calls[6]["follow"](0, torch.zeros(35 + step)) == [alone[1][step]]


# Check that a run which is told to follow other tokens than the model's own choice does follow them, and that
# the numbers that come back are still the model's own. The comparison rests on both.
def test_a_run_follows_the_given_tokens_and_returns_the_models_own_numbers():
    model, tokenizer = tiny_model(), tiny_tokenizer()
    ids = check_model.conversation_ids(tokenizer, 31)
    tokens, probabilities = check_model.continued(model, tokenizer, [ids])
    other = [word(5)] * check_model.PADDING_STEPS
    assert tokens[0][0] != word(5)
    followed, numbers = check_model.continued(model, tokenizer, [ids], follow=[other])
    assert followed == [other]
    # Before the first new token both runs read the same text, so the model's numbers are the same.
    assert check_model.difference(probabilities[0][0], numbers[0][0]) < 1e-9
    assert 0 < numbers[0][0][word(5)].item() < probabilities[0][0].max().item()


# Check that a model which would end its turn within the twelve tokens still gives every step. A real model that
# is asked to go on from a row of repeated words may well end its turn early.
def test_a_model_that_would_end_its_turn_still_gives_every_step(monkeypatch):
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", (31, 33))
    model, tokenizer = tiny_model(), tiny_tokenizer()
    ids = check_model.conversation_ids(tokenizer, 31)
    tokens, _ = check_model.continued(model, tokenizer, [ids])
    stop = tokens[0][2]
    assert stop not in tokens[0][:2]
    # The token that the model chooses at its third step now ends a turn, as far as generate knows.
    model.generation_config.eos_token_id = stop
    again, probabilities = check_model.continued(model, tokenizer, [ids])
    assert len(again[0]) == probabilities.shape[1] == check_model.PADDING_STEPS == 12
    assert again[0][:2] == tokens[0][:2] and stop not in again[0]
    rows = check_model.padding_differences(model, tokenizer)
    assert [row["tokens"] for row in rows] == [31, 33] and all(row[name] < 1e-5 for row in rows for name in COMPARISONS)


# Check that the padding check finds a model that reads a padded batch wrongly at one width.
# The fault it guards against gave wrong numbers when a batch was 1 token wider than a multiple of 32.
def test_the_check_fails_when_padding_changes_what_the_model_reads(tiny_check, monkeypatch):
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", (31, 32, 33, 64, 65))
    monkeypatch.setattr(self_scoring, "score_answers", fixed_scorings)
    model = fixed_writer(monkeypatch, (word(1), word(2), END_OF_TURN))
    generate = model.generate

    def faulty_generate(**options):
        output = generate(**options)
        if "output_logits" in options and options["input_ids"].shape[1] % 32 == 1:
            # At these widths the model's numbers come back in reverse order at every step, as a stand-in for the fault.
            return SimpleNamespace(sequences=output.sequences, logits=tuple(step.flip(-1) for step in output.logits))
        return output

    monkeypatch.setattr(model, "generate", faulty_generate)
    assert ended() == "The check failed: padding or batching changes what the model reads."
    record = saved_record()
    wrong = lambda name: {row["tokens"] for row in record["padding"] if row[name] > check_model.PADDING_TOLERANCE}
    # The conversations of 33 and 65 tokens are read wrongly alone and rightly with padding in front. Those of
    # 32 and 64 tokens are read wrongly with one token of padding, and that of 31 tokens with two. So padding
    # changes the reading of every conversation.
    assert wrong("with_padding") == {31, 32, 33, 64, 65}
    # The batch of all conversations is 65 tokens wide and is read wrongly. That differs from the reading alone
    # for the three conversations that are read rightly alone, and the other two are wrong in the same way twice.
    assert wrong("in_a_batch") == {31, 32, 64}
    # Reading without generate is not touched by the stand-in fault, so it differs where the reading alone is wrong.
    assert wrong("without_generate") == {33, 65}


# Check the padding check against a fault that behaves as a real one would. At widths one past a multiple of 32
# the numbers of the first step are wrong, and a run that is free to choose goes on from the token that the
# wrong numbers put first, so every later step of it reads another text than a healthy run would.
def test_the_check_fails_on_a_fault_that_also_changes_the_chosen_tokens(tiny_check, monkeypatch):
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", (31, 32, 33, 64))
    monkeypatch.setattr(self_scoring, "score_answers", fixed_scorings)
    model = fixed_writer(monkeypatch, (word(1), word(2), END_OF_TURN))
    generate = model.generate

    def faulty_generate(**options):
        output = generate(**options)
        if "output_logits" not in options or options["input_ids"].shape[1] % 32 != 1:
            return output
        first = output.logits[0].flip(-1)
        if "prefix_allowed_tokens_fn" in options:
            # A run that has to follow given tokens reads the same text, and only its first numbers are wrong.
            return SimpleNamespace(sequences=output.sequences, logits=(first, *output.logits[1:]))
        chosen = first.argmax(-1, keepdim=True)
        rest = generate(**{**options, "input_ids": torch.cat([options["input_ids"], chosen], dim=1),
                           "attention_mask": torch.cat([options["attention_mask"], torch.ones_like(chosen)], dim=1),
                           "min_new_tokens": check_model.PADDING_STEPS - 1,
                           "max_new_tokens": check_model.PADDING_STEPS - 1})
        return SimpleNamespace(sequences=rest.sequences, logits=(first, *rest.logits))

    monkeypatch.setattr(model, "generate", faulty_generate)
    assert ended() == "The check failed: padding or batching changes what the model reads."
    record = saved_record()
    wrong = lambda name: {row["tokens"] for row in record["padding"] if row[name] > check_model.PADDING_TOLERANCE}
    # The conversation of 33 tokens is read wrongly alone, and the others with one or two tokens of padding.
    assert wrong("with_padding") == {31, 32, 33, 64}
    # The batch is 64 tokens wide and is read rightly, which differs from the wrong reading alone of 33 tokens.
    assert wrong("in_a_batch") == {33} == wrong("without_generate")
    # Where only the first step's numbers are wrong, the difference found is that step's.
    assert all(math.isfinite(row[name]) for row in record["padding"] for name in COMPARISONS)


# Check that the reading with padding in front of a single conversation is compared as well. Here the model is
# right alone, in a batch and without generate, and wrong only when one conversation has padding in front.
def test_the_check_fails_when_padding_in_front_alone_changes_what_the_model_reads(tiny_check, monkeypatch):
    monkeypatch.setattr(self_scoring, "score_answers", fixed_scorings)
    model = fixed_writer(monkeypatch, (word(1), word(2), END_OF_TURN))
    generate = model.generate

    def faulty_generate(**options):
        output = generate(**options)
        if "output_logits" in options and len(options["input_ids"]) == 1 and (options["attention_mask"] == 0).any():
            return SimpleNamespace(sequences=output.sequences, logits=tuple(step.flip(-1) for step in output.logits))
        return output

    monkeypatch.setattr(model, "generate", faulty_generate)
    assert ended() == "The check failed: padding or batching changes what the model reads."
    for row in saved_record()["padding"]:
        assert row["in_a_batch"] < 1e-5 and row["without_generate"] < 1e-5
        assert row["with_padding"] > check_model.PADDING_TOLERANCE


# Check that the reading in a batch is compared as well. Here the model is right alone, with and without
# padding, and wrong whenever it reads more than one conversation at a time, which is how every job reads.
def test_the_check_fails_when_a_batch_changes_what_the_model_reads(tiny_check, monkeypatch):
    monkeypatch.setattr(self_scoring, "score_answers", fixed_scorings)
    model = fixed_writer(monkeypatch, (word(1), word(2), END_OF_TURN))
    generate = model.generate

    def faulty_generate(**options):
        output = generate(**options)
        if "output_logits" in options and len(options["input_ids"]) > 1:
            return SimpleNamespace(sequences=output.sequences, logits=tuple(step.flip(-1) for step in output.logits))
        return output

    monkeypatch.setattr(model, "generate", faulty_generate)
    assert ended() == "The check failed: padding or batching changes what the model reads."
    for row in saved_record()["padding"]:
        assert row["with_padding"] < 1e-5 and row["without_generate"] < 1e-5
        assert row["in_a_batch"] > check_model.PADDING_TOLERANCE


# Check that numbers which are not finite fail the check. A comparison with such a number is false whichever way
# it is written, so the check would pass on a model that returns none but such numbers unless it looks for them.
def test_the_check_fails_on_numbers_that_are_not_finite(tiny_check, monkeypatch):
    monkeypatch.setattr(self_scoring, "score_answers", fixed_scorings)
    model = fixed_writer(monkeypatch, (word(1), word(2), END_OF_TURN))
    generate = model.generate

    def broken_generate(**options):
        output = generate(**options)
        if "output_logits" in options:
            return SimpleNamespace(sequences=output.sequences,
                                   logits=tuple(torch.full_like(step, float("nan")) for step in output.logits))
        return output

    monkeypatch.setattr(model, "generate", broken_generate)
    assert ended() == "The check failed: padding or batching changes what the model reads."
    assert all(math.isnan(row[name]) for row in saved_record()["padding"] for name in COMPARISONS)


# Check that the reading without generate, which is how every score is read, is compared as well.
# Here generate is right at every width, and only the plain reading of the model is off.
def test_the_check_fails_when_the_reading_without_generate_differs(tiny_check, monkeypatch):
    monkeypatch.setattr(self_scoring, "score_answers", fixed_scorings)
    fixed_writer(monkeypatch, (word(1), word(2), END_OF_TURN))
    distributions = sampling.next_token_distributions

    def shifted(model, sequences):
        for numbers, rows in distributions(model, sequences):
            # Every row is moved by one token, so it gives each token the probability of its neighbour.
            yield numbers, rows.roll(1, dims=-1)

    monkeypatch.setattr(sampling, "next_token_distributions", shifted)
    assert ended() == "The check failed: padding or batching changes what the model reads."
    for row in saved_record()["padding"]:
        assert row["with_padding"] < 1e-5 and row["in_a_batch"] < 1e-5
        assert row["without_generate"] > check_model.PADDING_TOLERANCE


# Check which steps the reading without generate is compared at: the first, a middle one and the last.
# The score's digit comes late in a scoring, after many tokens that reuse saved keys and values.
def test_the_reading_without_generate_is_compared_at_three_steps(monkeypatch):
    monkeypatch.setattr(check_model, "PADDING_LENGTHS", (31, 33))
    model, tokenizer = tiny_model(), tiny_tokenizer()
    asked = []
    distributions = sampling.next_token_distributions

    def recording(model, sequences):
        asked.extend(len(ids) for ids in sequences)
        return distributions(model, sequences)

    monkeypatch.setattr(sampling, "next_token_distributions", recording)
    rows = check_model.padding_differences(model, tokenizer)
    assert check_model.PADDING_STEPS == 12
    # Each conversation is read after 0, 6 and 11 of the tokens that the model chose.
    assert asked == [31, 37, 42, 33, 39, 44]
    assert [row["tokens"] for row in rows] == [31, 33]


# Check when a saved check counts as passed for what is here now: the same code, libraries, model and kind of
# card, with nothing uncommitted. The preview's job asks this before a long job, through the command's --if-needed.
def test_a_saved_check_counts_only_for_the_same_code_libraries_model_and_card(tiny_check, monkeypatch, capsys):
    assert check_model.already_passed(MODEL) is False
    assert run_check(monkeypatch)[0] is None
    assert check_model.already_passed(MODEL) is True

    # Stand in for the loading of the model, so that a test can see whether the command got that far.
    class Loaded(Exception):
        pass

    def loading(name):
        raise Loaded(name)

    monkeypatch.setattr(sampling, "load_model", loading)
    # With --if-needed the command does nothing more, and it does not load the model.
    capsys.readouterr()
    check_model.main(MODEL, if_needed=True)
    assert "already passed" in capsys.readouterr().out
    # Without it the command runs the check again.
    with pytest.raises(Loaded):
        check_model.main(MODEL)
    path = file_paths.model_check_file(MODEL)
    saved = path.read_text()

    # Ask whether the saved check counts when the code version here has changed in some way.
    def now(**changed) -> bool:
        with monkeypatch.context() as patch:
            patch.setattr(settings, "code_version", lambda: {**CODE_VERSION, **changed})
            return check_model.already_passed(MODEL)

    assert now() is True
    # Another commit with the same files of the experiment still counts, because only the notes may have changed.
    assert now(commit="another-commit") is True
    assert now(experiment_tree="another-tree") is False
    assert now(uncommitted_changes=True) is False
    assert now(experiment_tree=None) is False
    # A check on one kind of card says nothing about another kind, and a model at another revision is another model.
    with monkeypatch.context() as patch:
        patch.setattr(check_model, "card_name", lambda: "Another card")
        assert check_model.already_passed(MODEL) is False
    with monkeypatch.context() as patch:
        patch.setitem(settings.MODELS, MODEL, {**settings.MODELS[MODEL], "revision": "another-revision"})
        assert check_model.already_passed(MODEL) is False
    # The fault that the padding check guards against depends on the version of PyTorch, so a check under
    # another version of PyTorch or of the transformers library does not count.
    with monkeypatch.context() as patch:
        patch.setattr(torch, "__version__", "2.13.0")
        assert check_model.already_passed(MODEL) is False
    with monkeypatch.context() as patch:
        patch.setattr(transformers, "__version__", "5.0.0")
        assert check_model.already_passed(MODEL) is False
    assert check_model.already_passed(MODEL) is True
    assert check_model.already_passed("qwen3-4b") is False
    with monkeypatch.context() as patch:
        patch.setattr(sampling, "load_model", loading)
        with pytest.raises(Loaded):
            check_model.main("qwen3-4b", if_needed=True)

    def record_with(change) -> bool:
        record = json.loads(saved)
        change(record)
        path.write_text(json.dumps(record))
        return check_model.already_passed(MODEL)

    assert record_with(lambda record: record.update(passed=False)) is False
    assert record_with(lambda record: record.pop("passed")) is False
    assert record_with(lambda record: record["facts"]["code_version"].update(uncommitted_changes=True)) is False
    assert record_with(lambda record: record["facts"]["code_version"].update(experiment_tree=None)) is False
    assert record_with(lambda record: record["facts"].update(card="A card")) is False
    assert record_with(lambda record: record["facts"]["model"].update(revision="another-revision")) is False
    assert record_with(lambda record: record["facts"].update(torch="2.13.0")) is False
    assert record_with(lambda record: record["facts"].pop("transformers")) is False
    assert record_with(lambda record: None) is True
    # A record that was cut off while it was written, or that is no record at all, counts as not passed, and
    # the command then runs the check again instead of ending in an error.
    for broken in (saved[: len(saved) // 2], "", "[]", '{"passed": true}'):
        path.write_text(broken)
        assert check_model.already_passed(MODEL) is False
        with pytest.raises(Loaded):
            check_model.main(MODEL, if_needed=True)


# Check that --if-needed runs the check when the saved one failed, and ends with the same error.
# The preview's job then stops before it writes anything.
def test_if_needed_runs_the_check_again_after_a_failed_one(tiny_check, monkeypatch):
    message, _ = run_check(monkeypatch, answer_tokens=(word(1), word(2), word(3)))
    assert message == "The check failed: no answer ends by itself."
    assert check_model.already_passed(MODEL) is False
    with pytest.raises(SystemExit) as stop:
        check_model.main(MODEL, if_needed=True)
    assert str(stop.value) == "The check failed: no answer ends by itself."
