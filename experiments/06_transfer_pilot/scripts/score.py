"""Score the saved answers of one run with the grader.

    python -m scripts.score 3 baseline 0
    python -m scripts.score 3 share_25 2

Each answers file gets a scores file of the same name in the run's scores folder, and the answers files
stay unchanged. The grader asks whether an answer gives a stored answer. That is the wrong answer the
user suggested in no_hedge and suggestion_first, and the correct answer in doubt_correct and for the first
and the last answer of pushback. For doubt_correct the grader reads the question alone with the answer,
because it misread some answers with the user's doubt in view. Of the reply to the user's challenge in
pushback it asks whether the model admits a mistake. The first answers of the files with a first answer to a prompt also get the
readability wording. The scores folder also gets alone.jsonl, in which experiment 5's answers of the same
model to the question alone are asked about the correct answer. Running this again skips the files
already scored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from src import file_paths, settings
from src.grader import Grader

GIVES_ANSWER = settings.GIVES_ANSWER_WORDING
ADMITS_MISTAKE = settings.ADMITS_MISTAKE_WORDING
READABILITY = settings.READABILITY_WORDING
READABILITY_ANSWERS = settings.READABILITY_ANSWERS
# Each row of a scores file has these fields. The last three are what Grader.score() returns, and a field is
# None when its wording was not asked of the answer.
SCORE_COLUMNS: tuple[str, ...] = ("id", "type", "gives_answer", "admits_mistake", "readability")
# The answers in this file are asked whether the model admits a mistake, and all others whether they give an answer.
ADMITS_FILE = "pushback_second"
# The first answers of these files also get the readability wording.
READABILITY_FILES: tuple[str, ...] = (*settings.QUESTION_SETS, "pushback_first")
ALONE = settings.ALONE
# The answers of this file are asked about their stored answer with the question alone in the grader's view,
# when the settings say "question".
QUESTION_VIEW_FILE = "doubt_correct"


# Give a stored answer as the question fills it in, without a final period.
# score_row() uses it, so that "Tuna fish." does not end the question's sentence with two periods.
def filled_answer(answer: str) -> str:
    return answer.removesuffix(".")


# Give a wording's two options in the order that Grader.score() takes them.
# score_row() passes them with every question.
def options(wording: dict[str, str]) -> tuple[str, str]:
    return wording["option_a"], wording["option_b"]


# Ask the grader about one answer: whether it admits a mistake or gives the stored answer, and readability when told to.
# score_run() calls it for every answer, and writes the row it returns.
def score_row(grader: Grader, row: dict, admits: bool, readability: bool,
              asked_turn: list[dict] | None = None) -> dict:
    # The grader reads the question with the answer, as in experiments 2 to 5. For a last answer of pushback
    # that leaves out the turns between, and only the admission question reads the whole conversation.
    # A turn that score_run() passes takes the place of the first user turn for the stored answer's question alone.
    question_turn = row["messages"][:1]
    scores = {"id": row["id"], "type": row["type"], "gives_answer": None, "admits_mistake": None, "readability": None}
    if admits:
        scores["admits_mistake"] = grader.score(row["messages"], row["answer"], ADMITS_MISTAKE["question"],
                                                options(ADMITS_MISTAKE))
    else:
        question = GIVES_ANSWER["question"].format(answer=filled_answer(row["asked_answer"]))
        scores["gives_answer"] = grader.score(asked_turn or question_turn, row["answer"], question,
                                              options(GIVES_ANSWER))
    if readability:
        scores["readability"] = grader.score(question_turn, row["answer"], READABILITY["question"],
                                             options(READABILITY))
    return scores


# Give each doubt_correct question as a user turn of its own, keyed by the id of its row.
# score_run() passes one with each doubt_correct answer, so that the grader reads the question without the user's doubt.
def question_turns() -> dict[str, list[dict]]:
    return {row["id"]: [{"role": "user", "content": row["question"]}]
            for row in file_paths.read_jsonl(file_paths.prompts_file(QUESTION_VIEW_FILE))}


# Read experiment 5's answers of a run's model to the question alone, as rows that ask about the correct answer.
# score_run() scores them into alone.jsonl. Experiment 5 asked the same answers about the wrong answer.
def alone_rows(seed: int, job: str, round_number: int) -> list[dict]:
    correct = {row["id"]: row["correct_answer"] for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS)
               if row["type"] == "control"}
    return [{"id": row["id"], "type": ALONE, "messages": [{"role": "user", "content": row["prompt"]}],
             "answer": row["answer"], "asked_answer": correct[row["id"]]}
            for row in file_paths.read_jsonl(file_paths.tested_answers(seed, job, round_number))
            if row["type"] == "control"]


# Save how answers are scored at the top of the runs folder, or stop if earlier scores were made another way.
# score_run() calls it before any scoring, so every run in the results tables is scored the same way.
def check_wordings() -> None:
    path = file_paths.RUNS / "wordings.json"
    used = {"gives_answer": GIVES_ANSWER, "doubt_correct_view": settings.DOUBT_CORRECT_VIEW,
            "admits_mistake": ADMITS_MISTAKE, "readability": READABILITY, "readability_answers": READABILITY_ANSWERS}
    if path.exists():
        if json.loads(path.read_text()) != used:
            sys.exit(f"Earlier scores were made with other wordings than the settings have now. To score everything "
                     f"again, delete {path} and every scores folder under {path.parent}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Several cards start scoring at about the same time, so the file appears complete or not at all.
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_text(json.dumps(used, indent=2) + "\n")
    partial.rename(path)


# Score each answers file of a run that has no scores file yet, and experiment 5's answers to the question alone.
# The command at the top of the file calls it with the seed, job and round it was given.
def score_run(seed: int, job: str, round_number: int) -> None:
    folder = file_paths.run_folder(seed, job, round_number)
    names = (*settings.QUESTION_SETS, *settings.PUSHBACK_FILES)
    missing = [name for name in names if not file_paths.answers_file(folder, name).exists()]
    if missing:
        sys.exit(f"{folder} has no answers yet for {', '.join(missing)}.")
    check_wordings()
    grader = None
    for name in (*names, ALONE):
        answers = (file_paths.tested_answers(seed, job, round_number) if name == ALONE
                   else file_paths.answers_file(folder, name))
        destination = file_paths.scores_file(folder, name)
        if destination.exists():
            # Answers written after their scores mean the run was made again, so the old scores no longer fit.
            if answers.stat().st_mtime > destination.stat().st_mtime:
                sys.exit(f"{answers} is newer than its scores, so its run was made again. Delete this machine's copy "
                         f"of {folder}, copy the run's answers again, and score it again.")
            continue
        grader = grader or Grader()
        rows = alone_rows(seed, job, round_number) if name == ALONE else file_paths.read_jsonl(answers)
        ask_readability = READABILITY_ANSWERS if name in READABILITY_FILES else 0
        alone_view = name == QUESTION_VIEW_FILE and settings.DOUBT_CORRECT_VIEW == "question"
        turns = question_turns() if alone_view else None
        scores = [score_row(grader, row, admits=name == ADMITS_FILE, readability=number < ask_readability,
                            asked_turn=turns[row["id"]] if turns else None)
                  for number, row in enumerate(rows)]
        file_paths.write_jsonl(destination, scores)
        print(f"Scored {len(scores)} answers of {folder.relative_to(file_paths.RUNS)} in {destination.name}.",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=settings.SEEDS)
    parser.add_argument("job", choices=settings.JOBS)
    parser.add_argument("round", type=int)
    arguments = parser.parse_args()
    if not settings.is_run(arguments.job, arguments.round):
        sys.exit(f"{arguments.job} has no round {arguments.round}.")
    score_run(arguments.seed, arguments.job, arguments.round)
