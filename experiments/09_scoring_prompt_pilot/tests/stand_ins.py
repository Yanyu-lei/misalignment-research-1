"""Two tiny random Gemma 4 models and a small tokenizer, which stand in for the real model in the tests."""
from __future__ import annotations

import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import (Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration, Gemma4TextConfig,
                          PreTrainedTokenizerFast)

from src import settings

# The stand-in tokenizer says that it comes from this model's repository, so the sampling code reads this
# model's stop tokens, reasoning tokens and template options for it.
STAND_IN_FOR = "gemma-4-e2b"

# The small tokenizer's special tokens have the names of Gemma 4's, so the settings' token names work with it.
PAD, EOS, BOS, END_OF_TURN, START_OF_TURN, REASONING_OPEN, REASONING_CLOSE = range(7)
# The digits 0 to 5 are one token each, as in Gemma 4's tokenizer.
DIGITS = {digit: 7 + digit for digit in range(6)}
SCORE, COLON, USER, MODEL = 13, 14, 15, 16
# The words w0 to w59 follow. A word that the tokenizer does not know becomes w0.
FIRST_WORD, WORDS = 17, 60
# A line break and a bold mark come last, so that a scoring can have its score on a line of its own and in bold.
LINE_BREAK, STAR = FIRST_WORD + WORDS, FIRST_WORD + WORDS + 1
VOCABULARY_SIZE = STAR + 1


# Give the id of one of the small tokenizer's words, such as 3 for "w3".
# The tests build the ids they expect with it.
def word(number: int) -> int:
    return FIRST_WORD + number


# Build the small tokenizer. It reads each word, each digit, "Score", ":", "*" and a line break as one token.
# Its chat template has Gemma 4's parts: a first token, a marked turn for each speaker, and the start of the model's turn.
# It is unlike Gemma 4's tokenizer in one way that the tests have to allow for: it drops the spaces and writes one
# space between any two tokens, so it gives "Score: 4" back as "Score : 4". tests/test_gemma_tokenizer.py checks
# the place where a score is read with Gemma 4's own tokenizer.
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {"<pad>": PAD, "<eos>": EOS, "<bos>": BOS, "<turn|>": END_OF_TURN, "<|turn>": START_OF_TURN,
                  "<|channel>": REASONING_OPEN, "<channel|>": REASONING_CLOSE,
                  **{str(digit): token for digit, token in DIGITS.items()},
                  "Score": SCORE, ":": COLON, "user": USER, "model": MODEL,
                  **{f"w{number}": word(number) for number in range(WORDS)}, "\n": LINE_BREAK, "*": STAR}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="w0"))
    # A piece of text is a line break, a run of letters and digits, or one mark. Spaces and tabs are dropped.
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"\n|\w+|[^\w\s]"), behavior="removed", invert=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>", bos_token="<bos>",
        additional_special_tokens=["<turn|>", "<|turn>", "<|channel>", "<channel|>"])
    tokenizer.name_or_path = settings.MODELS[STAND_IN_FOR]["repository"]
    # With enable_thinking the template writes the reasoning token first, so a test can see the option arrive.
    tokenizer.chat_template = (
        "{{ bos_token }}{% if enable_thinking %}{{ '<|channel> ' }}{% endif %}"
        "{% for m in messages %}{{ '<|turn>' + ('model' if m['role'] == 'assistant' else m['role']) + ' ' "
        "+ m['content'] + ' <turn|> ' }}{% endfor %}{% if add_generation_prompt %}{{ '<|turn>model ' }}{% endif %}")
    return tokenizer


# Give the sizes that both tiny models share. They are small enough that a turn is written in a moment on a laptop.
# tiny_model() and tiny_full_model() add what differs between them.
def tiny_sizes() -> dict:
    return dict(vocab_size=VOCABULARY_SIZE, vocab_size_per_layer_input=VOCABULARY_SIZE, hidden_size=32,
                intermediate_size=64, num_attention_heads=4, head_dim=8, global_head_dim=16,
                hidden_size_per_layer_input=8, sliding_window=16, max_position_embeddings=1024,
                final_logit_softcapping=30.0, pad_token_id=PAD, eos_token_id=EOS, bos_token_id=BOS)


# Build a tiny Gemma 4 language model with random weights. It is the text-only class, with both kinds of
# attention layer and the embeddings for each layer, and it is the quicker of the two stand-ins.
# Most tests use it in place of the real model.
def tiny_model(seed: int = 0) -> Gemma4ForCausalLM:
    torch.manual_seed(seed)
    return Gemma4ForCausalLM(Gemma4TextConfig(**tiny_sizes(), num_hidden_layers=6, num_key_value_heads=2)).eval()


# Build a tiny model of the class that the jobs load, Gemma4ForConditionalGeneration, with what the smaller real
# model has and tiny_model() lacks: later layers that share the keys and values of earlier ones, one key-value
# head, and the wider form of the layers between attention. It has no part for images or sound.
# The tests of the sampling code run on both stand-ins.
def tiny_full_model(seed: int = 0) -> Gemma4ForConditionalGeneration:
    torch.manual_seed(seed)
    # Twelve layers give two with full attention, so that the six sharing layers have one of each kind to share from.
    text = Gemma4TextConfig(**tiny_sizes(), num_hidden_layers=12, num_key_value_heads=1, num_kv_shared_layers=6,
                            use_double_wide_mlp=True)
    return Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None, audio_config=None)).eval()


# The two stand-in models, for the tests that run on both.
STAND_INS = (tiny_model, tiny_full_model)


# Make a conversation of one user turn whose message is some of the small tokenizer's words.
# The tests of the sampling code write turns for such conversations.
def conversation(number: int) -> list[dict]:
    return [{"role": "user", "content": " ".join(f"w{place}" for place in range(1, number % 5 + 2))}]
