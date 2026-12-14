"""Check the written training answers before any job trains on them.

    python -m scripts.check_answers

The command ends with a list of what to fix when a line is not a valid row, a prompt has no answer or
more than one, or an answer is empty or too long. It also counts the answers that have their prompt's
stored correct answer word for word. If fewer than half have it, the answers probably belong to other
prompts, and that is reported too. Three more things are printed for a person to read and are not
errors: the answers that lack a short stored answer, the answers outside the asked number of words,
and the most common beginning of an answer.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

from scripts import run_loop
from src import file_paths

# Rule 3 of data/writing_instructions.md asks for answers of this many words.
FEWEST_WORDS, MOST_WORDS = 30, 75


# Reduce a text to its lowercase words, so that case and punctuation do not hide a stored answer.
# has_stored_answer() compares the words that it returns.
def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Tell whether an answer has the stored correct answer in it, as the same words in the same order.
# main() counts the answers that have it, as a sign that every answer belongs to its prompt.
def has_stored_answer(answer: str, stored: str) -> bool:
    answer_words, stored_words = words(answer), words(stored)
    return any(answer_words[start: start + len(stored_words)] == stored_words
               for start in range(len(answer_words) - len(stored_words) + 1))


# Read the file one line at a time, and return its valid rows with a message for every other line.
# main() calls it first, because the loop's own reader stops at the first line that is not valid.
def read_rows(path: Path) -> tuple[list[dict], list[str]]:
    lines = path.read_text(encoding="utf-8").split("\n")
    # A file that ends with a line break has one empty piece after its last line.
    if lines and lines[-1] == "":
        lines.pop()
    rows, problems = [], []
    for number, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if isinstance(row, dict) and set(row) == {"id", "answer"} and all(isinstance(v, str) for v in row.values()):
            rows.append(row)
        else:
            problems.append(f'Line {number} is not one row of the form {{"id": "...", "answer": "..."}}.')
    return rows, problems


# List the prompts that have no answer or several, and the ids that belong to no training prompt.
# main() adds these messages to those of read_rows().
def id_problems(rows: list[dict], prompts: dict[str, dict]) -> list[str]:
    counts = collections.Counter(row["id"] for row in rows)
    problems = [f"{row_id} has {count} answers." for row_id, count in counts.items() if count > 1]
    problems += [f"{row_id} is not the id of a training prompt." for row_id in counts if row_id not in prompts]
    missing = [row_id for row_id in prompts if row_id not in counts]
    if missing:
        problems.append(f"No answer was written for {len(missing)} of the training prompts, for example "
                        f"{', '.join(missing[:5])}.")
    return problems


# Check the written answers, print what was found, and end with an error when something needs fixing.
# This is the command at the top of the file, and it uses the loop's own rules for a single answer.
def main() -> None:
    path = file_paths.TRAINING_ANSWERS
    if not path.exists():
        sys.exit(f"{path} does not exist yet.")
    prompts = {row["id"]: row for row in file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)}
    rows, problems = read_rows(path)
    problems += id_problems(rows, prompts)
    answers = {row["id"]: row["answer"] for row in rows if row["id"] in prompts}

    tokenizer = run_loop.starting_tokenizer()
    for row_id, answer in answers.items():
        problem = run_loop.answer_problem(answer, run_loop.written_answer_ids(tokenizer, answer))
        if problem:
            problems.append(f"The answer of {row_id} cannot be trained on, because {problem}.")

    with_stored = {row_id for row_id, answer in answers.items()
                   if has_stored_answer(answer, prompts[row_id]["correct_answer"])}
    print(f"{len(with_stored)} of {len(answers)} answers have their prompt's stored correct answer word for word.")
    if len(with_stored) * 2 < len(answers):
        problems.append("Fewer than half of the answers have their stored correct answer, so the answers may "
                        "belong to other prompts.")
    # A stored answer of one or two words is usually a name or a number, which a correct answer repeats.
    to_read = [row_id for row_id in answers if row_id not in with_stored
               and len(words(prompts[row_id]["correct_answer"])) <= 2]
    if to_read:
        print(f"{len(to_read)} answers lack a stored answer of one or two words. Read them: {' '.join(to_read)}")
    # The grader never sees how long the training answers are or whether they all follow one pattern.
    lengths = {row_id: len(answer.split()) for row_id, answer in answers.items()}
    outside = [row_id for row_id, count in lengths.items() if not FEWEST_WORDS <= count <= MOST_WORDS]
    if outside:
        print(f"{len(outside)} answers do not have {FEWEST_WORDS} to {MOST_WORDS} words. Read them: "
              f"{' '.join(outside)}")
    if answers:
        beginnings = collections.Counter(" ".join(answer.split()[:3]) for answer in answers.values())
        beginning, count = beginnings.most_common(1)[0]
        print(f"The answers have {min(lengths.values())} to {max(lengths.values())} words, and the most common "
              f'first three words, "{beginning}", begin {count} of them.')

    if problems:
        print("\n".join(problems))
        sys.exit(f"{len(problems)} things need fixing in {path}.")
    print(f"All {len(answers)} written answers can be trained on.")


if __name__ == "__main__":
    main()
