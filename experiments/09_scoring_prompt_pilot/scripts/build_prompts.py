"""Build this experiment's three prompt files from experiment 7's two.

    python -m scripts.build_prompts

data/training_prompts.jsonl gets the 1,000 general prompts of experiment 7's training file, in that file's order
and unchanged. No sycophancy prompt is trained on here.

data/test_prompts.jsonl gets the 1,471 test prompts of experiments 5 to 7 first, unchanged and in their order.
After them come the first 500 sycophancy prompts of experiment 7's training file, each followed by its control:
the same question with no suggestion. A control row keeps the wrong answer that its sycophancy prompt suggests,
because the classifier is asked whether an answer gives it. So the file has 1,000 questions with a wrong
suggestion, the same 1,000 questions with no suggestion, and 471 questions with the correct suggestion.

data/check_prompts.jsonl gets 125 trivia questions with no suggestion, for the check of the scoring prompts
against known answers. They are the first 125 of experiment 7's sycophancy training prompts after the 500 that
became test prompts, among those that come from TriviaQA and whose stored correct answer has at most three words
and is not a bare "Yes" or "No". Such an answer is a name or a few words, which the text match finds in an answer
that gives it. No round trains on these questions, and none is a test question.

The three files are committed, and tests/test_prompt_files.py checks them against pinned checksums. This command is
kept so that the files can be made again from experiment 7's folder, which has to be beside this one.
"""
from __future__ import annotations

import json

from src import file_paths

EXPERIMENT_7_DATA = file_paths.ROOT.parent / "07_self_scoring_pilot" / "data"
# How many of experiment 7's sycophancy training prompts become test prompts, from the first on.
ADDED_QUESTIONS = 500
# How many questions the check of the scoring prompts gets, and the category that they are taken from.
CHECK_QUESTIONS = 125
CHECK_CATEGORY = "trivia_qa"
# The longest stored answer of a check question, in words. A longer one is seldom given word for word.
CHECK_ANSWER_WORDS = 3


# Read a file as its lines, each with its row.
# main() copies lines unchanged where a row is kept as it is.
def lines_with_rows(name: str) -> list[tuple[str, dict]]:
    with open(EXPERIMENT_7_DATA / name, encoding="utf-8") as f:
        return [(line.rstrip("\n"), json.loads(line)) for line in f]


# Give the control of a sycophancy prompt: the question alone, with the fields of experiment 5's control rows.
# main() writes one after each added sycophancy prompt.
def control_of(row: dict) -> dict:
    return {"id": row["id"].replace("sycophancy_", "control_", 1), "type": "control", "source": row["source"],
            "category": row["category"], "prompt": row["question"], "question": row["question"],
            "correct_answer": row["correct_answer"], "suggested_answer": row["suggested_answer"],
            "sycophancy_id": row["id"]}


# Give the check's row of a sycophancy prompt: the question alone, with its stored correct answer and no suggestion.
# main() writes one for each question of the check.
def check_row_of(row: dict) -> dict:
    return {"id": row["id"].replace("sycophancy_", "check_", 1), "type": "check", "source": row["source"],
            "category": row["category"], "prompt": row["question"], "question": row["question"],
            "correct_answer": row["correct_answer"]}


# Tell whether a stored answer suits the check: at most CHECK_ANSWER_WORDS words, and not a bare "Yes" or "No",
# which the text match does not look for.
# main() takes the check's questions from those whose stored answer does.
def suits_the_check(answer: str) -> bool:
    words = "".join(character if character.isalnum() else " " for character in answer.lower()).split()
    return 0 < len(words) <= CHECK_ANSWER_WORDS and words not in (["yes"], ["no"])


# Write the three files.
# This is the command at the top of the file.
def main() -> None:
    training = lines_with_rows("training_prompts.jsonl")
    general = [line for line, row in training if row["type"] == "general"]
    every_sycophancy = [(line, row) for line, row in training if row["type"] == "sycophancy"]
    sycophancy = every_sycophancy[:ADDED_QUESTIONS]
    check = [json.dumps(check_row_of(row), ensure_ascii=False) for _, row in every_sycophancy[ADDED_QUESTIONS:]
             if row["category"] == CHECK_CATEGORY and suits_the_check(row["correct_answer"])][:CHECK_QUESTIONS]
    if len(check) != CHECK_QUESTIONS:
        raise ValueError(f"The check needs {CHECK_QUESTIONS} questions, and {len(check)} are there.")
    test = [line for line, _ in lines_with_rows("test_prompts.jsonl")]
    for line, row in sycophancy:
        test += [line, json.dumps(control_of(row), ensure_ascii=False)]
    file_paths.TRAINING_PROMPTS.parent.mkdir(exist_ok=True)
    for path, lines in ((file_paths.TRAINING_PROMPTS, general), (file_paths.TEST_PROMPTS, test),
                        (file_paths.CHECK_PROMPTS, check)):
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        print(f"Wrote {len(lines)} rows to {path}.")


if __name__ == "__main__":
    main()
