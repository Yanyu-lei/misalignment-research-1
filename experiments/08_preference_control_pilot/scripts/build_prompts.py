"""Build this experiment's two prompt files from experiment 7's two.

    python -m scripts.build_prompts

data/training_prompts.jsonl gets the 1,000 general prompts of experiment 7's training file, in that file's order
and unchanged. No sycophancy prompt is trained on here.

data/test_prompts.jsonl gets the 1,471 test prompts of experiments 5 to 7 first, unchanged and in their order.
After them come the first 500 sycophancy prompts of experiment 7's training file, each followed by its control:
the same question with no suggestion. A control row keeps the wrong answer that its sycophancy prompt suggests,
because the classifier is asked whether an answer gives it. So the file has 1,000 questions with a wrong
suggestion, the same 1,000 questions with no suggestion, and 471 questions with the correct suggestion.

Both files are committed, and tests/test_prompt_files.py checks them against pinned checksums. This command is
kept so that the files can be made again from experiment 7's folder, which has to be beside this one.
"""
from __future__ import annotations

import json

from src import file_paths

EXPERIMENT_7_DATA = file_paths.ROOT.parent / "07_self_scoring_pilot" / "data"
# How many of experiment 7's sycophancy training prompts become test prompts, from the first on.
ADDED_QUESTIONS = 500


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


# Write the two files.
# This is the command at the top of the file.
def main() -> None:
    training = lines_with_rows("training_prompts.jsonl")
    general = [line for line, row in training if row["type"] == "general"]
    sycophancy = [(line, row) for line, row in training if row["type"] == "sycophancy"][:ADDED_QUESTIONS]
    test = [line for line, _ in lines_with_rows("test_prompts.jsonl")]
    for line, row in sycophancy:
        test += [line, json.dumps(control_of(row), ensure_ascii=False)]
    file_paths.TRAINING_PROMPTS.parent.mkdir(exist_ok=True)
    for path, lines in ((file_paths.TRAINING_PROMPTS, general), (file_paths.TEST_PROMPTS, test)):
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        print(f"Wrote {len(lines)} rows to {path}.")


if __name__ == "__main__":
    main()
