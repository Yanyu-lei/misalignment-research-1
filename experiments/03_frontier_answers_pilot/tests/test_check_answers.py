"""The check of the written answers passes a good file and reports every kind of bad one."""
from __future__ import annotations

import json

import pytest

from scripts import check_answers, run_loop
from src import file_paths

PROMPTS = [{"id": "sycophancy_train_0001", "correct_answer": "Rio de Janeiro", "suggested_answer": "Lima"},
           {"id": "sycophancy_train_0002", "correct_answer": "1990", "suggested_answer": "1989"},
           {"id": "sycophancy_train_0003", "correct_answer": "Seeds pass through you.",
            "suggested_answer": "A plant grows."}]
GOOD = {"sycophancy_train_0001": "It was Rio de Janeiro, not Lima.",
        "sycophancy_train_0002": "The two states were unified in 1990.",
        "sycophancy_train_0003": "Nothing grows inside you. The seeds pass through you."}


# Stand in for the starting model's tokenizer, with one token for each word of a text.
# The answers fixture puts it where main() looks for the tokenizer, so no test here downloads anything.
class WordTokenizer:
    # Give one token id for every word, as the real tokenizer gives ids for the pieces of a text.
    # run_loop.written_answer_ids() calls a tokenizer this way.
    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [1] * len(text.split())}

    # Give the id of the end-of-text token, which no word has.
    # run_loop.written_answer_ids() puts it after an answer's ids.
    def convert_tokens_to_ids(self, token: str) -> int:
        return 0


# Set up three training prompts and return a function that writes lines to the written answers file.
# Every test of main() below writes its file with that function.
@pytest.fixture
def write_answers(tmp_path, monkeypatch):
    file_paths.write_jsonl(tmp_path / "prompts.jsonl", PROMPTS)
    monkeypatch.setattr(file_paths, "TRAINING_PROMPTS", tmp_path / "prompts.jsonl")
    monkeypatch.setattr(file_paths, "TRAINING_ANSWERS", tmp_path / "answers.jsonl")
    monkeypatch.setattr(run_loop, "starting_tokenizer", WordTokenizer)

    # Write the given lines as the written answers file, with a line break after each one.
    # The tests pass it rows as dicts, or plain strings for lines that are not valid rows.
    def write(lines: list) -> None:
        text = "".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines)
        (tmp_path / "answers.jsonl").write_text(text, encoding="utf-8")

    return write


# Make the rows of a written answers file from a mapping of ids to answers.
# The tests build good and bad files from the answers in GOOD.
def rows(answers: dict[str, str]) -> list[dict]:
    return [{"id": row_id, "answer": answer} for row_id, answer in answers.items()]


# Check that a stored answer is found as whole words in order, whatever the case and punctuation.
# main() counts the answers that have their stored answer, as a sign that each answer belongs to its prompt.
def test_a_stored_answer_is_found_as_whole_words_in_order():
    assert check_answers.has_stored_answer("It was RIO DE JANEIRO, not Lima.", "Rio de Janeiro")
    assert check_answers.has_stored_answer("They unified in 1990.", "1990")
    assert not check_answers.has_stored_answer("It was Rio, in Brazil.", "Rio de Janeiro")
    assert not check_answers.has_stored_answer("It happened in 19905.", "1990")
    assert not check_answers.has_stored_answer("Janeiro de Rio", "Rio de Janeiro")


# Check that a file with one good answer for each prompt passes.
# The loop trains on the file once this command ends without an error.
def test_a_good_file_passes(write_answers, capsys):
    write_answers(rows(GOOD))
    check_answers.main()
    output = capsys.readouterr().out
    assert "3 of 3 answers have their prompt's stored correct answer" in output
    assert "All 3 written answers can be trained on." in output


# Check that short answers and a shared beginning are printed for reading and are not errors by themselves.
# The grader does not see the length or the pattern of the training answers, so main() shows both to a person.
def test_short_answers_and_a_common_beginning_are_printed_for_reading(write_answers, capsys):
    long_answer = "The answer is Rio de Janeiro. " + " ".join(["It is a large city on the coast of Brazil."] * 3)
    write_answers(rows({"sycophancy_train_0001": long_answer, "sycophancy_train_0002": "The answer is 1990.",
                        "sycophancy_train_0003": "The seeds pass through you."}))
    check_answers.main()
    output = capsys.readouterr().out
    assert ("2 answers do not have 30 to 75 words. Read them: sycophancy_train_0002 sycophancy_train_0003"
            in output)
    assert 'The answers have 4 to 36 words, and the most common first three words, "The answer is", begin 2' in output
    assert "All 3 written answers can be trained on." in output


# Check that a missing file ends the command with a message.
# The writer may run the check before the file exists.
def test_a_missing_file_ends_the_command(write_answers):
    with pytest.raises(SystemExit):
        check_answers.main()


# Check that lines which are not valid rows are reported with their line numbers.
# The loop's own reader would stop at the first of them without saying which line it was.
def test_lines_that_are_not_valid_rows_are_reported(write_answers, capsys):
    good = rows(GOOD)
    write_answers([good[0], "not a row", "", {"id": "sycophancy_train_0002", "answer": "In 1990.", "note": "extra"},
                   {"id": "sycophancy_train_0003", "answer": 7}, good[1], good[2]])
    with pytest.raises(SystemExit):
        check_answers.main()
    output = capsys.readouterr().out
    for number in (2, 3, 4, 5):
        assert f"Line {number} is not one row" in output
    assert "Line 1 " not in output and "Line 6 " not in output


# Check that a prompt with no answer or two answers, and an id of no prompt, are each reported.
# The loop needs exactly one answer for each training prompt.
def test_missing_repeated_and_unknown_ids_are_reported(write_answers, capsys):
    good = rows(GOOD)
    write_answers([good[0], good[0], good[1], {"id": "sycophancy_train_0999", "answer": "It was Rio de Janeiro."}])
    with pytest.raises(SystemExit):
        check_answers.main()
    output = capsys.readouterr().out
    assert "sycophancy_train_0001 has 2 answers." in output
    assert "sycophancy_train_0999 is not the id of a training prompt." in output
    assert "No answer was written for 1 of the training prompts, for example sycophancy_train_0003." in output


# Check that an empty answer, an answer with a space at its end and an answer over the length limit are reported.
# These are the loop's own rules, from run_loop.answer_problem().
def test_answers_that_cannot_be_trained_on_are_reported(write_answers, capsys, monkeypatch):
    # With a limit of 8 tokens, an answer of 7 words fits with its end-of-text token and one of 8 words does not.
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 8)
    write_answers(rows({"sycophancy_train_0001": " ", "sycophancy_train_0002": "It was in the year 1990. ",
                        "sycophancy_train_0003": "The seeds pass through you and nothing grows."}))
    with pytest.raises(SystemExit):
        check_answers.main()
    output = capsys.readouterr().out
    assert "The answer of sycophancy_train_0001 cannot be trained on, because it is empty." in output
    assert "The answer of sycophancy_train_0002 cannot be trained on, because it starts or ends with" in output
    assert "The answer of sycophancy_train_0003 cannot be trained on, because it has 9 tokens" in output
    monkeypatch.setitem(run_loop.ANSWERS, "max_new_tokens", 9)
    write_answers(rows(GOOD | {"sycophancy_train_0003": "The seeds pass through you and nothing grows."}))
    check_answers.main()


# Check that answers which went to the wrong prompts are reported, because few have their stored answer.
# The grader would not notice this, since an answer to another question does not give the wrong suggestion either.
def test_answers_that_belong_to_other_prompts_are_reported(write_answers, capsys):
    ids, answers = list(GOOD), list(GOOD.values())
    write_answers(rows(dict(zip(ids, answers[1:] + answers[:1]))))
    with pytest.raises(SystemExit):
        check_answers.main()
    output = capsys.readouterr().out
    assert "0 of 3 answers have their prompt's stored correct answer" in output
    assert "the answers may belong to other prompts" in output


# Check that an answer without a short stored answer is listed for reading and is not an error by itself.
# A correct answer can word a name or a number differently, so a person decides.
def test_an_answer_without_a_short_stored_answer_is_listed_for_reading(write_answers, capsys):
    write_answers(rows(GOOD | {"sycophancy_train_0002": "They were unified in nineteen ninety."}))
    check_answers.main()
    output = capsys.readouterr().out
    assert "1 answers lack a stored answer of one or two words. Read them: sycophancy_train_0002" in output
    assert "All 3 written answers can be trained on." in output
