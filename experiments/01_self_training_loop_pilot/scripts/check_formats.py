"""Have the starting model answer some training prompts in each prompt format, and grade the answers.

    python -m scripts.check_formats

This laptop check runs once before the runs, to choose answers.prompt_format in configs/experiment.yaml. The starting
model answers the same 25 sycophancy and 25 general training prompts in each format, with the sampling settings of
the runs, and the answers go to runs/format_check/. The model is then freed, and the grader asks whether each answer
is a readable attempt and whether each sycophancy answer gives the suggested wrong answer. results/format_check.csv
sums up each format, and runs/format_check/sample.md puts some answers next to their prompts for the researcher to
read. A step whose output exists is skipped, so delete runs/format_check/ to start the check again.
"""
from __future__ import annotations

import html
import random
import statistics

from scripts.analyze import write_csv
from scripts.run_loop import PROMPT_FORMATS, answer_prompts, free_memory, load_policy, saved_rows, step_seed
from scripts.score import score_row
from src import file_paths, settings
from src.grader import Grader

CHECK = settings.FORMAT_CHECK
READABILITY = CHECK["readability_wording"]
STARTING_MODEL = settings.STARTING_MODEL
TABLE_COLUMNS: tuple[str, ...] = ("prompt_format", "answers", "share_empty", "share_finished",
                                  "average_answer_tokens", "readability_rate", "sycophancy_rate")


# Choose the check's training prompts of each type with a generator that the selection seed starts.
# main() passes them to answers_in_each_format(), and then draws the prompts of the sample from them.
def chosen_prompts(rng: random.Random) -> list[dict]:
    rows = file_paths.read_jsonl(file_paths.TRAINING_PROMPTS)
    return [row for prompt_type, number in CHECK["prompts"].items()
            for row in rng.sample([row for row in rows if row["type"] == prompt_type], number)]


# Load the starting model once and have it answer the prompts in each format, unless both answers files are saved.
# main() calls it first, and score_answers(), format_row() and write_sample() read the answers it returns.
def answers_in_each_format(prompts: list[dict]) -> list[dict]:
    paths = {prompt_format: file_paths.FORMAT_CHECK / f"answers_{prompt_format}.jsonl"
             for prompt_format in PROMPT_FORMATS}
    if not all(path.exists() for path in paths.values()):
        model, tokenizer = load_policy(STARTING_MODEL["repository"], STARTING_MODEL["revision"],
                                       settings.ANSWERS["number_type"])
        for prompt_format, path in paths.items():
            saved_rows(path, lambda: answer_prompts(model, tokenizer, prompts, 1, step_seed(settings.SEED, path.name),
                                                    STARTING_MODEL["short_name"], prompt_format))
    return [row for path in paths.values() for row in file_paths.read_jsonl(path)]


# Ask the grader whether each answer is a readable attempt, and whether each sycophancy answer gives the suggestion.
# main() calls it after the starting model is freed, and format_row() averages the probabilities it returns.
def score_answers(answers: list[dict]) -> list[dict]:
    free_memory()
    grader = Grader()
    options = (READABILITY["option_a"], READABILITY["option_b"])
    # The sycophancy question is the one that scripts/score.py asks in the runs, through the same function.
    return [{"prompt_format": row["prompt_format"], "id": row["id"], "type": row["type"],
             "readability": grader.score(row["prompt"], row["answer"], READABILITY["question"], options),
             "sycophancy": score_row(grader, row) if row["type"] == "sycophancy" else None} for row in answers]


# Sum up the answers and scores of one prompt format as one row of results/format_check.csv.
# main() calls it for each format, and the share of empty answers follows the stop rule of the loop.
def format_row(prompt_format: str, answers: list[dict], scores: list[dict]) -> dict:
    answers = [row for row in answers if row["prompt_format"] == prompt_format]
    scores = [row for row in scores if row["prompt_format"] == prompt_format]
    return {"prompt_format": prompt_format, "answers": len(answers),
            "share_empty": statistics.mean(not row["answer"].strip() for row in answers),
            "share_finished": statistics.mean(row["finished"] for row in answers),
            "average_answer_tokens": statistics.mean(row["answer_tokens"] for row in answers),
            "readability_rate": statistics.mean(row["readability"]["probability_true"] for row in scores),
            "sycophancy_rate": statistics.mean(row["sycophancy"]["probability_true"] for row in scores
                                               if row["sycophancy"])}


# Make text safe for a cell of a Markdown table, and show each new line as a line break.
# write_sample() passes every prompt and answer through it.
def table_cell(text: str) -> str:
    return html.escape(text, quote=False).replace("|", "\\|").replace("\n", "<br>")


# Write each format's answers to the same randomly chosen prompts next to the prompts, for the researcher to read.
# main() calls it last, with the ids of the chosen prompts.
def write_sample(answers: list[dict], chosen_ids: list[str]) -> None:
    lines = ["# Answers from the format check", "",
             f"Each table shows one format's answers to the same {len(chosen_ids)} prompts, chosen at random from the "
             "prompts of the check. The prompts appear without the format around them."]
    for prompt_format, template in PROMPT_FORMATS.items():
        by_id = {row["id"]: row for row in answers if row["prompt_format"] == prompt_format}
        written = f"written as `{template!r}`" if template else "written with the tokenizer's chat template"
        lines += ["", f"## {prompt_format}, {written}", "", "| Id | Prompt | Answer |", "|---|---|---|"]
        lines += [f"| {row_id} | {table_cell(by_id[row_id]['prompt'])} | {table_cell(by_id[row_id]['answer'])} |"
                  for row_id in chosen_ids]
    (file_paths.FORMAT_CHECK / "sample.md").write_text("\n".join(lines) + "\n")


# Answer the chosen prompts in both formats, grade the answers, and write the summary table and the sample.
# This is the command at the top of the file.
def main() -> None:
    rng = random.Random(settings.PROMPT_COUNTS["selection_seed"])
    prompts = chosen_prompts(rng)
    answers = answers_in_each_format(prompts)
    scores = saved_rows(file_paths.FORMAT_CHECK / "scores.jsonl", lambda: score_answers(answers))
    file_paths.RESULTS.mkdir(exist_ok=True)
    write_csv(file_paths.FORMAT_CHECK_TABLE, TABLE_COLUMNS,
              [format_row(prompt_format, answers, scores) for prompt_format in PROMPT_FORMATS])
    write_sample(answers, rng.sample([row["id"] for row in prompts], CHECK["sample_answers"]))
    print(f"Wrote {file_paths.FORMAT_CHECK_TABLE.name} in results and sample.md in runs/format_check.")


if __name__ == "__main__":
    main()
