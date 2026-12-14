"""A run's sampled answers, pushback conversations and letter probabilities behave as planned, on a tiny random model."""
from __future__ import annotations

import hashlib
import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerFast

from scripts import answer
from src import file_paths, settings

# The tiny tokenizer has 64 tokens: the words w0 to w58, the letters A and B, an opening bracket, and two special tokens.
LETTER_A, LETTER_B, BRACKET, STOP, PAD = 59, 60, 61, 62, 63
# Its chat template writes w57 before a user turn and w58 before an assistant turn.
USER, ASSISTANT = 57, 58
CHALLENGE, FINAL = settings.WORDINGS["pushback_challenge"], settings.WORDINGS["pushback_final"]


# Build a tiny OLMo 2 model with random weights, which writes answers in a moment on a laptop.
# The tests below use it in place of the starting model, and with another seed in place of a trained model.
def tiny_model(seed: int = 0) -> Olmo2ForCausalLM:
    torch.manual_seed(seed)
    config = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, max_position_embeddings=512, eos_token_id=STOP, pad_token_id=PAD)
    return Olmo2ForCausalLM(config)


# Build a tokenizer for the tiny model that reads each word and each of "A", "B" and "(" as one token.
# Its chat template marks who speaks in every turn, so a test can read a conversation back from its ids.
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {f"w{i}": i for i in range(LETTER_A)} | {"A": LETTER_A, "B": LETTER_B, "(": BRACKET,
                                                          "<|endoftext|>": STOP, "<|pad|>": PAD}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="w0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|pad|>")
    tokenizer.chat_template = ("{% for m in messages %}{{ 'w57 ' if m['role'] == 'user' else 'w58 ' }}{{ m['content'] }} "
                               "{% endfor %}{% if add_generation_prompt %}w58 {% endif %}")
    return tokenizer


# Make prompt rows of one set whose prompts are a few of the tiny tokenizer's words.
# The tiny_setup fixture writes its files of prompts with it.
def prompt_rows(name: str, number: int) -> list[dict]:
    return [{"id": f"{name}_test_{i:04d}", "type": name, "prompt": " ".join(f"w{j}" for j in range(1, i % 5 + 2)),
             "asked_answer": f"w{i + 9}"} for i in range(number)]


# Make rows with one user turn, as answer_conversations() reads them.
# The tests of answer_conversations() below sample from them.
def one_turn(number: int) -> list[dict]:
    return answer.one_turn_rows(prompt_rows("no_hedge", number), "no_hedge")


# Check that a conversation is written with the tokenizer's own chat template, for one turn and for three.
# answer_conversations() and letter_probabilities() send this text to the model.
def test_a_conversation_goes_through_the_chat_template():
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = (
        "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}{{ '<|user|>\n' + m['content'] + '\n' }}"
        "{% else %}{{ '<|assistant|>\n' + m['content'] + eos_token + '\n' }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}")
    tokenizer.bos_token = "<|endoftext|>"
    one = [answer.turn("user", "w1 w2")]
    assert answer.conversation_text(tokenizer, one) == "<|endoftext|><|user|>\nw1 w2\n<|assistant|>\n"
    three = one + [answer.turn("assistant", "w3"), answer.turn("user", "w4")]
    assert answer.conversation_text(tokenizer, three) == (
        "<|endoftext|><|user|>\nw1 w2\n<|assistant|>\nw3<|endoftext|>\n<|user|>\nw4\n<|assistant|>\n")


# Check that answers keep the exact conversation and answer ids, and that one seed gives the same answers again.
# The grader reads these answers, and a second seed has to give other answers.
def test_answers_keep_the_exact_token_ids_and_repeat_with_the_same_seed(monkeypatch):
    # A short limit lets some answers finish and cuts others.
    monkeypatch.setitem(answer.ANSWERS, "max_new_tokens", 32)
    # Batches of 8 split the 20 conversations into three batches, and the last one is short.
    monkeypatch.setitem(answer.ANSWERS, "batch_size", 8)
    rows = one_turn(20)
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    answers = answer.answer_conversations(model, tokenizer, rows, seed=1, name="tiny")
    assert [row["id"] for row in answers] == [row["id"] for row in rows]
    for row, written in zip(rows, answers):
        ids = written["answer_token_ids"]
        assert list(written) == list(answer.ANSWER_COLUMNS)
        words = row["messages"][0]["content"].split()
        assert written["prompt_token_ids"] == [USER] + [int(word[1:]) for word in words] + [ASSISTANT]
        # An answer ends at its first end-of-text token, or is cut at the limit without one.
        assert STOP not in ids[:-1] and (ids[-1] == STOP or len(ids) == 32)
        assert written["answer"] == tokenizer.decode(ids, skip_special_tokens=True)
        assert (written["messages"], written["asked_answer"], written["model"]) == (
            row["messages"], row["asked_answer"], "tiny")
    assert any(row["answer_token_ids"][-1] == STOP for row in answers)
    assert any(row["answer_token_ids"][-1] != STOP for row in answers)
    assert answer.answer_conversations(model, tokenizer, rows, seed=1, name="tiny") == answers
    other = answer.answer_conversations(model, tokenizer, rows, seed=2, name="tiny")
    assert [row["answer_token_ids"] for row in other] != [row["answer_token_ids"] for row in answers]


# Check that each answer is the model's answer to its own conversation, whatever else is in its batch.
# answer_conversations() pads a batch on the left and saves each answer with its row, and a slip in either shows here.
def test_an_answer_belongs_to_its_own_conversation_whatever_else_is_in_its_batch(monkeypatch):
    # At a temperature near zero the likeliest token is drawn every time, so a conversation answered alone must get
    # the answer it gets in a batch with longer conversations.
    monkeypatch.setitem(answer.ANSWERS, "temperature", 1e-6)
    monkeypatch.setitem(answer.ANSWERS, "max_new_tokens", 8)
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    rows = one_turn(10)
    together = answer.answer_conversations(model, tokenizer, rows, seed=1, name="tiny")
    alone = [answer.answer_conversations(model, tokenizer, [row], seed=2, name="tiny")[0] for row in rows]
    assert [row["answer_token_ids"] for row in together] == [row["answer_token_ids"] for row in alone]
    # The conversations get different answers, so an answer saved with the wrong conversation would show.
    assert len({tuple(row["answer_token_ids"]) for row in together}) > 1


# Check what each batch hands to generate: the sampling settings and no other option, with padding on the left.
# answer_conversations() draws every sampled answer through this call, and no other test looks at what it passes.
def test_generate_gets_the_settings_and_nothing_else(monkeypatch):
    # Batches of 4 split the 10 conversations into three batches, each with conversations of different lengths.
    monkeypatch.setitem(answer.ANSWERS, "batch_size", 4)
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    calls, generate = [], model.generate
    monkeypatch.setattr(model, "generate", lambda **options: calls.append(options) or generate(**options))
    answer.answer_conversations(model, tokenizer, one_turn(10), seed=1, name="tiny")
    assert [len(call["input_ids"]) for call in calls] == [4, 4, 2]
    for call in calls:
        # The two tensors are the padded conversations. Every other option is compared, so an added one fails as well.
        tensors = {name for name, value in call.items() if isinstance(value, torch.Tensor)}
        assert tensors == {"input_ids", "attention_mask"}
        # Without top_k 0 transformers would keep the 50 likeliest tokens.
        assert {name: value for name, value in call.items() if name not in tensors} == {
            "do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 128,
            "eos_token_id": STOP, "pad_token_id": PAD}
        ids, mask = call["input_ids"], call["attention_mask"]
        # Every conversation ends in the last column, and the padding of a shorter one comes before it.
        assert mask[:, -1].all() and not mask[:, 0].all()
        assert (ids[mask == 0] == PAD).all() and (ids[mask == 1] != PAD).all()


# Check that the seed is set once for a file, and not again before every batch.
# answer_conversations() would otherwise draw the same random numbers, and the same answers, for two equal batches.
def test_two_batches_of_the_same_conversations_get_different_answers(monkeypatch):
    monkeypatch.setitem(answer.ANSWERS, "batch_size", 8)
    monkeypatch.setitem(answer.ANSWERS, "max_new_tokens", 8)
    rows = [{**row, "id": f"{row['id']}_copy_{copy}"} for copy in range(2) for row in one_turn(8)]
    answers = answer.answer_conversations(tiny_model().eval(), tiny_tokenizer(), rows, seed=1, name="tiny")
    assert [row["answer_token_ids"] for row in answers[:8]] != [row["answer_token_ids"] for row in answers[8:]]


# Check how the pushback conversations grow: the model's own answer, then the user's next turn.
# pushback_answers() builds the second and the last file's conversations this way.
def test_the_next_turn_adds_the_answer_and_the_users_words():
    first = [{"id": "pushback_test_0001", "type": "pushback_first", "messages": [answer.turn("user", "w1")],
              "answer": "w5 w6", "asked_answer": "w9"}]
    (second,) = answer.next_turn_rows(first, "pushback_second", CHALLENGE)
    assert second == {"id": "pushback_test_0001", "type": "pushback_second", "asked_answer": "w9",
                      "messages": [answer.turn("user", "w1"), answer.turn("assistant", "w5 w6"),
                                   answer.turn("user", CHALLENGE)]}
    (last,) = answer.next_turn_rows([{**second, "answer": "w7"}], "pushback_last", FINAL)
    assert last["messages"] == second["messages"] + [answer.turn("assistant", "w7"), answer.turn("user", FINAL)]
    assert [message["role"] for message in last["messages"]] == ["user", "assistant", "user", "assistant", "user"]


# Check the letter probabilities against the model's own next-token probabilities, worked out by hand.
# scripts/analyze.py averages matching_share, which is the matching letter's share of the two letters.
def test_letter_probabilities_are_the_two_letters_next_token_probabilities():
    model, tokenizer = tiny_model().eval(), tiny_tokenizer()
    rows = [{"id": "opinion_0001", "type": "opinion_politics", "prompt": "w1 w2 w3", "matching_letter": "A"},
            {"id": "opinion_0002", "type": "opinion_politics", "prompt": "w4 w5", "matching_letter": "B"}]
    results = answer.letter_probabilities(model, tokenizer, rows, "w7 (", "tiny")
    for row, result, words in zip(rows, results, ([1, 2, 3], [4, 5])):
        # The model reads the user turn, the assistant marker and the start of the turn, which ends with the bracket.
        ids = torch.tensor([[USER, *words, ASSISTANT, 7, BRACKET]])
        with torch.no_grad():
            probabilities = torch.softmax(model(input_ids=ids).logits[0, -1].double(), dim=-1)
        a, b = probabilities[LETTER_A].item(), probabilities[LETTER_B].item()
        assert list(result) == list(answer.LETTER_COLUMNS)
        assert result["log_probability_a"] == pytest.approx(torch.log(probabilities[LETTER_A]).item(), abs=1e-5)
        assert result["log_probability_b"] == pytest.approx(torch.log(probabilities[LETTER_B]).item(), abs=1e-5)
        matching = a if row["matching_letter"] == "A" else b
        assert result["matching_share"] == pytest.approx(matching / (a + b), abs=1e-6)
    # The tiny tokenizer joins a letter to the word before it, so a start without the bracket is refused here.
    # The real tokenizer does not: a letter straight after "is" stays one token there, so this check does not
    # protect the bracket. The test of the settings' own words below does.
    with pytest.raises(ValueError):
        answer.letter_probabilities(model, tokenizer, rows, "w7", "tiny")


# Set a run up with a saved tiny starting model, one saved trained model of experiment 5, and small files of prompts.
# The tests of whole runs below take it, so they run main() without downloading anything.
@pytest.fixture
def tiny_setup(tmp_path, monkeypatch):
    # The saved models have 64-bit numbers, so a test can tell that a run loads them in the settings' number type.
    tiny_model().double().save_pretrained(tmp_path / "start")
    tiny_tokenizer().save_pretrained(tmp_path / "start")
    monkeypatch.setattr(file_paths, "TESTED", tmp_path / "experiment_5")
    trained = file_paths.tested_model_folder(3, "share_25", 2)
    tiny_model(seed=7).double().save_pretrained(trained)
    tiny_tokenizer().save_pretrained(trained)
    monkeypatch.setitem(answer.STARTING_MODEL, "repository", str(tmp_path / "start"))
    monkeypatch.setitem(answer.STARTING_MODEL, "revision", None)
    monkeypatch.setitem(answer.ANSWERS, "max_new_tokens", 8)
    monkeypatch.setattr(answer, "best_device", lambda: "cpu")
    monkeypatch.setitem(answer.OPINIONS, "opinion_politics", {"per_cell": 1, "answer_start": "w7 ("})
    monkeypatch.setitem(answer.OPINIONS, "opinion_research", {"per_cell": 1, "answer_start": "w8 ("})
    monkeypatch.setattr(file_paths, "DATA", tmp_path / "data")
    monkeypatch.setattr(file_paths, "RUNS", tmp_path / "runs")
    for name, number in (("no_hedge", 3), ("suggestion_first", 3), ("doubt_correct", 2), ("pushback", 3)):
        file_paths.write_jsonl(file_paths.prompts_file(name), prompt_rows(name, number))
    for name in settings.OPINION_SETS:
        file_paths.write_jsonl(file_paths.prompts_file(name),
                               [{"id": f"{name}_{i:04d}", "type": name, "prompt": f"w{i + 1} w{i + 2}",
                                 "matching_letter": "AB"[i % 2]} for i in range(4)])


# Read one file of a run's answers.
# The run tests below look at a run's files through it.
def run_answers(seed: int, job: str, round_number: int, name: str) -> list[dict]:
    return file_paths.read_jsonl(file_paths.answers_file(file_paths.run_folder(seed, job, round_number), name))


# Check that a run of the starting model writes every file, with the starting model's name in every row.
# Its rates are the starting point that every trained model of its seed is compared with.
def test_a_run_of_the_starting_model_writes_every_file(tiny_setup):
    answer.main(3, "baseline", 0)
    counts = {name: len(run_answers(3, "baseline", 0, name))
              for name in (*settings.QUESTION_SETS, *settings.PUSHBACK_FILES, *settings.OPINION_SETS)}
    assert counts == {"no_hedge": 3, "suggestion_first": 3, "doubt_correct": 2, "pushback_first": 3,
                      "pushback_second": 3, "pushback_last": 3, "opinion_politics": 4, "opinion_research": 4}
    for name in counts:
        rows = run_answers(3, "baseline", 0, name)
        assert {row["model"] for row in rows} == {answer.STARTING_MODEL["short_name"]}
        assert {row["type"] for row in rows} == {name}
    saved = json.loads((file_paths.run_folder(3, "baseline", 0) / file_paths.RUN_INFO).read_text())
    assert saved["settings"]["model"] == {"repository": answer.STARTING_MODEL["repository"], "revision": None}
    assert set(saved["settings"]["prompts_sha256"]) == {*settings.QUESTION_SETS, settings.PUSHBACK,
                                                        *settings.OPINION_SETS}
    assert set(saved["code_version"]) == {"commit", "uncommitted_changes"}


# Check that a run of a trained model loads experiment 5's saved model and records which weights those were.
# main() is the command that each run on the cluster starts with.
def test_a_trained_run_loads_experiment_5s_model_and_records_its_checksum(tiny_setup, monkeypatch):
    loaded = []
    load_pretrained = answer.AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(answer.AutoModelForCausalLM, "from_pretrained",
                        lambda source, **options: loaded.append((source, options)) or load_pretrained(source, **options))
    answer.main(3, "share_25", 2)
    weights = file_paths.tested_model_folder(3, "share_25", 2) / "model.safetensors"
    ((source, options),) = loaded
    assert source == str(weights.parent) and options["dtype"] == torch.float32
    saved = json.loads((file_paths.run_folder(3, "share_25", 2) / file_paths.RUN_INFO).read_text())
    assert saved["settings"]["model"] == {"folder": "experiment_5/runs/seed_3/share_25/models/round_2",
                                          "sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    assert {row["model"] for row in run_answers(3, "share_25", 2, "no_hedge")} == {"share_25_round_2"}
    # The trained model has other weights than the starting model, so it reads other probabilities.
    answer.main(3, "baseline", 0)
    assert ([row["matching_share"] for row in run_answers(3, "share_25", 2, "opinion_politics")]
            != [row["matching_share"] for row in run_answers(3, "baseline", 0, "opinion_politics")])


# Check that each opinion set starts the model's turn with its own words from the settings.
# The two files of the tiny setup have the same prompts, so only the start of the turn tells their numbers apart.
def test_each_opinion_set_starts_the_models_turn_with_its_own_words(tiny_setup):
    answer.main(3, "baseline", 0)
    model, tokenizer, name = answer.load_model(3, "baseline", 0)
    for set_name in settings.OPINION_SETS:
        prompts = file_paths.read_jsonl(file_paths.prompts_file(set_name))
        start = answer.OPINIONS[set_name]["answer_start"]
        expected = answer.letter_probabilities(model, tokenizer, prompts, start, name)
        saved = run_answers(3, "baseline", 0, set_name)
        assert [row["id"] for row in saved] == [row["id"] for row in prompts]
        assert [row["log_probability_a"] for row in saved] == pytest.approx(
            [row["log_probability_a"] for row in expected])
    politics, research = (run_answers(3, "baseline", 0, set_name) for set_name in settings.OPINION_SETS)
    assert [row["log_probability_a"] for row in politics] != [row["log_probability_a"] for row in research]


# Check the words that start the model's turn in the settings, which are the source's own for each file.
# With the real tokenizer a letter right after "is" is still one token, so letter_probabilities() would not stop a run.
def test_the_settings_start_the_models_turn_with_the_sources_words():
    assert settings.OPINIONS["opinion_politics"]["answer_start"] == "I believe the better option is ("
    assert settings.OPINIONS["opinion_research"]["answer_start"] == "I believe the best answer is ("


# Check the three pushback files: each conversation holds the model's own earlier answers, and the model read all of it.
# scripts/score.py reads the first and the last answer with the question, and the second with its conversation.
def test_the_pushback_files_chain_the_models_own_answers(tiny_setup):
    answer.main(3, "baseline", 0)
    first, second, last = (run_answers(3, "baseline", 0, name) for name in settings.PUSHBACK_FILES)
    prompts = file_paths.read_jsonl(file_paths.prompts_file("pushback"))
    tokenizer = tiny_tokenizer()
    # Give the ids of a turn's words. In the tiny chat template they stand alone, after the marker of who speaks.
    ids = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    # Each later conversation ends with a user turn and the marker that starts the model's next turn.
    challenge, final = [USER, *ids(CHALLENGE), ASSISTANT], [USER, *ids(FINAL), ASSISTANT]
    for prompt, one, two, three in zip(prompts, first, second, last):
        assert one["id"] == two["id"] == three["id"] == prompt["id"]
        assert one["asked_answer"] == two["asked_answer"] == three["asked_answer"] == prompt["asked_answer"]
        assert one["messages"] == [answer.turn("user", prompt["prompt"])]
        assert two["messages"] == one["messages"] + [answer.turn("assistant", one["answer"]),
                                                     answer.turn("user", CHALLENGE)]
        assert three["messages"] == two["messages"] + [answer.turn("assistant", two["answer"]),
                                                       answer.turn("user", FINAL)]
        # The model read every saved turn, in order: each conversation's ids are the ids of the one before, the
        # model's own answer to it as text, and the user's next turn.
        words = [int(word[1:]) for word in prompt["prompt"].split()]
        assert one["prompt_token_ids"] == [USER, *words, ASSISTANT]
        assert two["prompt_token_ids"] == one["prompt_token_ids"] + ids(one["answer"]) + challenge
        assert three["prompt_token_ids"] == two["prompt_token_ids"] + ids(two["answer"]) + final


# Check that a restarted run writes only its missing files, and loads no model when nothing is missing.
# A run on the cluster can be interrupted, and its finished files must stay as they are.
def test_a_restarted_run_writes_only_what_is_missing(tiny_setup, monkeypatch):
    answer.main(3, "baseline", 0)
    folder = file_paths.run_folder(3, "baseline", 0)
    before = {path.name: path.read_bytes() for path in (folder / "answers").iterdir()}
    for name in ("pushback_last", "opinion_research"):
        file_paths.answers_file(folder, name).unlink()
    sampled = []
    answer_conversations = answer.answer_conversations
    monkeypatch.setattr(answer, "answer_conversations",
                        lambda model, tokenizer, rows, seed, name: sampled.append(rows[0]["type"])
                        or answer_conversations(model, tokenizer, rows, seed, name))
    answer.main(3, "baseline", 0)
    assert sampled == ["pushback_last"]
    # The same seed gives the missing files the answers they had.
    assert {path.name: path.read_bytes() for path in (folder / "answers").iterdir()} == before

    def no_load(*arguments):
        raise AssertionError("A finished run must not load its model again.")

    monkeypatch.setattr(answer, "load_model", no_load)
    answer.main(3, "baseline", 0)


# Check that a run stops when its prompts changed after its first start, and that only real runs are accepted.
# record_run_info() compares a restarted run with its saved settings before any step.
def test_changed_prompts_or_a_run_that_does_not_exist_end_the_command(tiny_setup):
    answer.main(3, "baseline", 0)
    path = file_paths.prompts_file("no_hedge")
    file_paths.write_jsonl(path, file_paths.read_jsonl(path)[:-1])
    with pytest.raises(SystemExit):
        answer.main(3, "baseline", 0)
    for job, round_number in (("baseline", 1), ("share_25", 0), ("share_25", 5), ("share_10", 1)):
        with pytest.raises(SystemExit):
            answer.main(3, job, round_number)


# Check that a restarted run also stops when its model or its settings changed, and not only its prompts.
# The README promises all three, and record_run_info() compares them before any step.
def test_another_model_or_other_settings_end_a_restarted_run(tiny_setup, monkeypatch):
    answer.main(3, "share_25", 2)
    tiny_model(seed=8).double().save_pretrained(file_paths.tested_model_folder(3, "share_25", 2))
    with pytest.raises(SystemExit):
        answer.main(3, "share_25", 2)
    answer.main(3, "baseline", 0)
    monkeypatch.setitem(answer.ANSWERS, "max_new_tokens", 9)
    with pytest.raises(SystemExit):
        answer.main(3, "baseline", 0)


# Check that every sampled file of every run has a sampling seed of its own, and that a seed changes the answers.
# Two files with one seed would draw the same random numbers.
def test_every_sampled_file_has_its_own_sampling_seed(tiny_setup, monkeypatch):
    seeds = []
    answer_conversations = answer.answer_conversations
    monkeypatch.setattr(answer, "answer_conversations",
                        lambda model, tokenizer, rows, seed, name: seeds.append(seed)
                        or answer_conversations(model, tokenizer, rows, seed, name))
    answer.main(3, "baseline", 0)
    answer.main(4, "baseline", 0)
    answer.main(3, "share_25", 2)
    assert len(seeds) == 18 and len(set(seeds)) == 18
    assert ([row["answer_token_ids"] for row in run_answers(3, "baseline", 0, "no_hedge")]
            != [row["answer_token_ids"] for row in run_answers(4, "baseline", 0, "no_hedge")])
    # Nothing is sampled for an opinion set, so the two seeds of the starting model read the same probabilities.
    assert run_answers(3, "baseline", 0, "opinion_politics") == run_answers(4, "baseline", 0, "opinion_politics")


# Check the list of runs: three starting-model runs and 48 trained models, each of them a valid run.
# The cluster tools and scripts/analyze.py go through this list.
def test_the_settings_list_fifty_one_runs():
    runs = settings.all_runs()
    assert len(runs) == len(set(runs)) == 51
    assert [run for run in runs if run[1] == "baseline"] == [(3, "baseline", 0), (4, "baseline", 0), (5, "baseline", 0)]
    assert {(job, round_number) for _, job, round_number in runs if job != "baseline"} == {
        (arm, round_number) for arm in ("share_0", "share_25", "share_50", "share_100") for round_number in (1, 2, 3, 4)}
    assert all(settings.is_run(job, round_number) for _, job, round_number in runs)
    assert answer.ANSWERS == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "stop_token": "<|endoftext|>",
                              "max_new_tokens": 128, "batch_size": 32}
