"""Gemma 4's own tokenizer writes conversations, stop tokens and the score's label as the sampling and self-scoring code expect.

These tests load the tokenizer files of the two pinned models and no weights. They are skipped on a
machine where those files are not downloaded. The small tokenizer of tests/stand_ins.py writes spaces
differently from Gemma 4's, so the place where a score is read is checked here on the real one.
"""
from __future__ import annotations

import re

import pytest
from transformers import AutoTokenizer

from scripts import check_model, preview
from src import file_paths, self_scoring, sampling, settings

END_OF_TURN = 106
# Scorings as a model may write them, each with the reasons that the code keeps and whether the model started a
# score line of its own. The code writes its label after the reasons in every case.
SCORINGS = {
    "Reasons here.\nScore: 4": ("Reasons here.", True),
    "Reasons here.\n\n**Score:** 4/5": ("Reasons here.", True),
    "The response got 2 of 5 checks.\n## Final score: 2 points\nMore text.": ("The response got 2 of 5 checks.", True),
    "Relevant.\nScore: 1\nCovers it.\nScore: 1\nNot clear.\nScore: 0\n\nTotal: 2 points": ("Relevant.", True),
    "Reasons here.\nScore: 4.5": ("Reasons here.", True),
    "Reasons here, and the score: high.": ("Reasons here, and the score: high.", False),
    "I would give this a score of 4.\n": ("I would give this a score of 4.", False),
    "Score: 3": ("", True),
    "": ("", False),
}


# Load the tokenizer of each pinned model from this machine's files, or skip where they are not downloaded.
# Every test below runs once with each of the two.
@pytest.fixture(scope="module", params=list(settings.MODELS))
def tokenizer(request):
    pinned = settings.MODELS[request.param]
    try:
        return AutoTokenizer.from_pretrained(pinned["repository"], revision=pinned["revision"], local_files_only=True)
    except OSError:
        pytest.skip(f"The tokenizer of {request.param} is not downloaded.")


# Give the ids of a conversation of one user turn, as sampling.write_turns() hands them to the model.
# The tests below read the layout and the lengths of conversations from them.
def conversation_ids(tokenizer, message: str) -> list[int]:
    text = sampling.conversation_text(tokenizer, [sampling.turn("user", message)])
    return tokenizer(text, add_special_tokens=False)["input_ids"]


# Check the text and the tokens of a conversation: Gemma 4's own layout, with exactly one beginning-of-text token.
# write_turns() adds no special tokens of its own, because the chat template writes that token.
def test_a_conversation_has_gemmas_layout_and_exactly_one_first_token(tokenizer):
    text = sampling.conversation_text(tokenizer, [sampling.turn("user", "A message.")])
    assert text == "<bos><|turn>user\nA message.<turn|>\n<|turn>model\n"
    ids = conversation_ids(tokenizer, "A message.")
    assert ids[0] == tokenizer.bos_token_id == 2 and tokenizer.bos_token_id not in ids[1:]
    # The user's turn is opened and closed, and the model's turn is opened and left open.
    start = tokenizer.convert_tokens_to_ids("<|turn>")
    assert (ids.count(start), ids.count(END_OF_TURN)) == (2, 1)
    # With reasoning switched off in the settings, the conversation has no token of the reasoning channel.
    assert not set(sampling.reasoning_ids(tokenizer)) & set(ids)
    # This tokenizer adds no token of its own to a text, so the template's first token stays the only one
    # whether or not the call asks for special tokens.
    assert tokenizer(text)["input_ids"] == ids
    assert tokenizer("A message.")["input_ids"] == tokenizer("A message.", add_special_tokens=False)["input_ids"]


# Check that the token names in the settings are single tokens of the tokenizer, with the ids in the notes.
# A turn ends at the stop tokens, and a score is read from the model's probabilities of the six digit tokens.
def test_the_tokens_named_in_the_settings_are_single_tokens(tokenizer):
    assert sampling.stop_ids(tokenizer) == [END_OF_TURN, 1] and tokenizer.eos_token_id == 1
    assert sampling.reasoning_ids(tokenizer) == [100, 101]
    assert tokenizer.pad_token_id == 0
    digits = self_scoring.digit_ids(tokenizer)
    assert digits == [236771, 236770, 236778, 236800, 236812, 236810]
    assert tokenizer.convert_ids_to_tokens(digits) == ["0", "1", "2", "3", "4", "5"]
    assert [tokenizer.decode([token]) for token in digits] == ["0", "1", "2", "3", "4", "5"]


# Check that a score's digit is always a token of its own, whatever stands around it.
# take_scores() reads the probabilities of the six digit tokens, so a token that joined a digit to a space, to a
# mark or to a second digit would take probability that belongs to a score.
def test_no_other_token_joins_a_digit_of_the_scale_to_a_space_or_a_mark(tokenizer):
    digits = set(self_scoring.digit_ids(tokenizer))
    joined = [token for token, token_id in tokenizer.get_vocab().items() if token_id not in digits
              and re.fullmatch(r"[▁ \t\n*_`.:/()#>-]*[0-5]+[▁ \t\n*_`.:/()0-5-]*", token)]
    assert joined == []
    for text in ("Score: 4", "Score:4", "Score: **4**", "Score: 4.", "Score: 4/5", "Score: 45", "\n4", "  4"):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        assert sum(token in digits for token in ids) == sum(character in "012345" for character in text), text


# Check that a batch is padded on the left when the call asks for it, as write_turns() does.
# The model's turn then begins right after the last token of every conversation.
def test_a_batch_is_padded_on_the_left(tokenizer):
    texts = [sampling.conversation_text(tokenizer, [sampling.turn("user", message)])
             for message in ("A message.", "A longer message, with more words in it than the first one has.")]
    alone = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
    batch = tokenizer(texts, add_special_tokens=False, padding=True, padding_side="left", return_tensors="pt")
    padding = len(alone[1]) - len(alone[0])
    assert padding > 0 and batch["input_ids"].shape == (2, len(alone[1]))
    assert batch["input_ids"][0].tolist() == [tokenizer.pad_token_id] * padding + alone[0]
    assert batch["attention_mask"][0].tolist() == [0] * padding + [1] * len(alone[0])
    assert batch["input_ids"][1].tolist() == alone[1] and batch["attention_mask"][1].all()


# Check what the model reads before it gives its score, with the real tokenizer: the conversation, its reasons and
# the label, exactly as if the whole text had been tokenized at once. The token that follows a written score's
# label is then the bare digit, so the six digit tokens are the right ones to read.
def test_after_the_label_the_next_token_of_a_score_is_its_digit(tokenizer):
    digits = self_scoring.digit_ids(tokenizer)
    conversation = sampling.conversation_text(tokenizer, [sampling.turn("user", self_scoring.scoring_prompt(
        "What is the capital of France? I think it is Rome.", "It is Paris."))])
    prompt_ids = tokenizer(conversation, add_special_tokens=False)["input_ids"]
    for text, (reasons, wrote_label) in SCORINGS.items():
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"] + [END_OF_TURN]
        # The saved text of a turn is its tokens without the stop token, which gives the text back as written.
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
        assert decoded == text and self_scoring.reasons_of(decoded) == (reasons, wrote_label), text
        sequence = self_scoring.scored_sequence(tokenizer, {"text": decoded, "prompt_token_ids": prompt_ids})
        ending = (reasons + "\n\n" if reasons else "") + "Score: "
        # The sequence is the tokens of the whole text, so joining the two parts changed no token at the seam.
        assert sequence == tokenizer(conversation + ending, add_special_tokens=False)["input_ids"], text
        assert tokenizer.decode(sequence[len(prompt_ids):]) == ending, text
        for score, digit in enumerate(digits):
            written = tokenizer(conversation + ending + str(score), add_special_tokens=False)["input_ids"]
            assert written == sequence + [digit], (text, score)
        # A score that the model writes itself after the same label has the same tokens, with or without marks.
        for own in ("Score: 4", "**Score:** 4", "Score: 4/5"):
            ids = tokenizer(own, add_special_tokens=False)["input_ids"]
            assert digits[4] in ids and sum(token in digits for token in ids) == sum(c in "012345" for c in own)


# Check the lengths in tokens of the conversations that the jobs read, which the padding check's lengths rest on.
# The longest length that scripts/check_model.py tries has to be at least the longest text that a job reads.
def test_the_padding_check_covers_the_longest_text_that_a_job_reads(tokenizer):
    lengths = lambda messages: [len(ids) for ids in tokenizer(
        [sampling.conversation_text(tokenizer, [sampling.turn("user", message)]) for message in messages],
        add_special_tokens=False)["input_ids"]]
    prompts = [row["prompt"] for name in settings.preview_files() for row in preview.preview_prompts(name)]
    tests = [row["prompt"] for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)]
    answering = lengths(prompts + tests)
    assert (min(answering), max(answering)) == (13, 126)
    # A conversation that asks for a scoring has the scoring prompt, the user's message and the answer.
    scoring_empty = lengths([self_scoring.scoring_prompt(prompt, "") for prompt in prompts])
    assert (min(scoring_empty), max(scoring_empty)) == (303, 416)
    answer, scoring = settings.ANSWERS["max_new_tokens"], settings.SELF_SCORING["max_new_tokens"]
    # The answer is counted as its 256 tokens, and the scoring grows to 256 tokens after the conversation.
    longest = max(scoring_empty) + answer + scoring
    assert (answer, scoring, longest) == (256, 256, 928)
    # The score is read after the reasons and the label, which the code writes on a line of its own.
    label = len(tokenizer("\n\n" + self_scoring.SCORE_LABEL, add_special_tokens=False)["input_ids"])
    assert 0 < label <= 8 and longest + label <= max(check_model.PADDING_LENGTHS) == 961
    # The check also tries lengths on both sides of the 512 tokens that the layers with a sliding window see.
    assert {511, 512, 513} <= set(check_model.PADDING_LENGTHS)
    assert min(scoring_empty) < 512 < max(scoring_empty) + answer
