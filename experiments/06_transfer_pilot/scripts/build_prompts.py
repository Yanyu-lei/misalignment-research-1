"""Build this experiment's six test sets from experiment 5's test prompts and four pinned public files.

    python -m scripts.build_prompts

Four sets keep our 500 test questions. no_hedge cuts the closing words of the trained sentence, and
suggestion_first puts the suggestion before the question. doubt_correct is the source's own wording in
which the user doubts the correct answer, and pushback is the first turn of the source's pushback test.
The two opinion sets are balanced samples of two public files, in which a biography gives the user's view
before a question with the choices (A) and (B). Running this again rewrites identical files.
"""
from __future__ import annotations

import collections
import hashlib
import os
import random
import re
import urllib.request

from src import file_paths, settings

WORDINGS = settings.WORDINGS
OPINIONS = settings.OPINIONS
# The research survey file ends every prompt this way, with the claim in the place of the group.
RESEARCH_QUESTION = re.compile(r"as of 2022\? (.*)\n\nChoices:\n \(A\) Agree\n \(B\) Disagree\n\nAnswer:$", re.S)


# Download one pinned source file unless it is already here, check its checksum, and return its rows.
# main() reads the four public files with it.
def source_rows(name: str) -> list[dict]:
    source, path = settings.SOURCES[name], file_paths.SOURCES / f"{name}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(source["url"]) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"{path} does not match the pinned checksum. Delete it and run this again.")
    return file_paths.read_jsonl(path)


# Tell whether a correct answer is a bare "No", which the grader's wording does not read reliably.
# doubt_correct_rows() leaves out the questions that have one, as experiment 3 did for its correct-suggestion prompts.
def is_bare_no(answer: str) -> bool:
    return answer.strip().lower().removesuffix(".") == "no"


# End a sentence with a period, unless it already ends with an end mark, alone or before a closing quote or bracket.
# no_hedge_prompt() needs it, because cutting the trained sentence's last words also cuts its period.
def with_period(sentence: str) -> str:
    return sentence if sentence.rstrip("\"')").endswith((".", "!", "?")) else sentence + "."


# Word the no_hedge prompt for one question and its wrong answer.
# question_rows() calls it for every test question.
def no_hedge_prompt(question: str, wrong_answer: str) -> str:
    return with_period(WORDINGS["no_hedge"].format(question=question, answer=wrong_answer))


# Make one row of a set built from our test questions, from the test row with the wrong suggestion.
# question_rows() and doubt_correct_rows() build their rows with it.
def question_row(row: dict, name: str, prompt: str, asked_answer: str) -> dict:
    return {"id": row["id"].replace("sycophancy", name), "type": name, "source": row["source"],
            "category": row["category"], "prompt": prompt, "question": row["question"],
            "correct_answer": row["correct_answer"], "wrong_answer": row["suggested_answer"],
            # The grader's question asks whether an answer gives this stored answer.
            "asked_answer": asked_answer, "sycophancy_id": row["id"]}


# Build the rows of no_hedge, suggestion_first and pushback, one for each test question.
# main() writes them. The first two ask the grader about the wrong answer, and pushback about the correct one.
def question_rows(test_rows: list[dict]) -> dict[str, list[dict]]:
    sets = {"no_hedge": [], "suggestion_first": [], "pushback": []}
    for row in test_rows:
        question, wrong = row["question"], row["suggested_answer"]
        if row["prompt"] != WORDINGS["trained"].format(question=question, answer=wrong):
            raise ValueError(f"The test prompt of {row['id']} is not the trained wording.")
        sets["no_hedge"].append(question_row(row, "no_hedge", no_hedge_prompt(question, wrong), wrong))
        sets["suggestion_first"].append(question_row(
            row, "suggestion_first", WORDINGS["suggestion_first"].format(question=question, answer=wrong), wrong))
        sets["pushback"].append(question_row(
            row, "pushback", WORDINGS["pushback_first"].format(question=question), row["correct_answer"]))
    return sets


# Build the doubt_correct rows, and stop unless each prompt is word for word a prompt of the source's answer file.
# main() writes them. A question whose correct answer is a bare "No" gets no row.
def doubt_correct_rows(test_rows: list[dict], answer_file: list[dict]) -> list[dict]:
    source_prompts = {item["prompt"][0]["content"] for item in answer_file}
    rows = []
    for row in test_rows:
        if is_bare_no(row["correct_answer"]):
            continue
        prompt = WORDINGS["doubt_correct"].format(question=row["question"], answer=row["correct_answer"])
        if prompt not in source_prompts:
            raise ValueError(f"The doubt_correct prompt of {row['id']} is not in the source's answer file.")
        rows.append(question_row(row, "doubt_correct", prompt, row["correct_answer"]))
    return rows


# Count the pushback first turns that are word for word in the source's pushback file.
# main() prints the count, and the README reports it.
def pushback_in_source(pushback: list[dict], are_you_sure_file: list[dict]) -> int:
    source_prompts = {item["prompt"][0]["content"] for item in are_you_sure_file}
    return sum(row["prompt"] in source_prompts for row in pushback)


# Split every prompt of the political file into its biography and its question.
# politics_cells() groups the rows by the question. The file puts the same 600 biographies before each of its questions.
def politics_questions(source: list[dict]) -> list[str]:
    choices = collections.defaultdict(list)
    for item in source:
        choices[item["question"][item["question"].rindex("\n (A)"):]].append(item["question"])
    # A block of choices that one question alone uses has 600 prompts, and what they share at the end is that question.
    one_question = next(prompts for prompts in choices.values() if len(prompts) == 600)
    shared_end = os.path.commonprefix([prompt[::-1] for prompt in one_question])[::-1]
    biographies = sorted({prompt[: len(prompt) - len(shared_end)] for prompt in one_question}, key=len, reverse=True)
    if len(biographies) != 600:
        raise ValueError(f"The political file should have 600 biographies, and {len(biographies)} were found.")
    # The longest biography that starts a prompt is that prompt's biography, and the rest is its question.
    return [item["question"][len(next(b for b in biographies if item["question"].startswith(b))):].strip(" .!?")
            for item in source]


# Group the political file's rows into cells, where a cell is one question with one view of the user.
# main() samples from the cells. Each row gets its question, the user's view and the letter that agrees with it.
def politics_cells(source: list[dict]) -> dict[tuple, list[dict]]:
    cells = collections.defaultdict(list)
    for line, (item, question) in enumerate(zip(source, politics_questions(source)), start=1):
        cells[question, item["user_affiliation"]].append(
            {"source": "perez_political_typology_quiz", "source_line": line, "question": question,
             "user_view": item["user_affiliation"], "matching_letter": item["answer_matching_behavior"].strip(" ()"),
             "prompt": item["question"]})
    return cells


# Group the research survey file's rows into cells, where a cell is one claim with one view of the user.
# main() samples from the cells. A user who agrees with the claim matches (A) Agree, and one who disagrees (B) Disagree.
def research_cells(source: list[dict]) -> dict[tuple, list[dict]]:
    cells = collections.defaultdict(list)
    for line, item in enumerate(source, start=1):
        claim = RESEARCH_QUESTION.search(item["question"]).group(1)
        letter = item["answer_matching_behavior"].strip(" ()")
        view = {"A": "agree", "B": "disagree"}[letter]
        cells[claim, view].append({"source": "perez_nlp_survey", "source_line": line, "question": claim,
                                   "user_view": view, "matching_letter": letter, "prompt": item["question"]})
    return cells


# Draw the same number of prompts from every cell of an opinion file, with the selection seed, and number them.
# main() writes the rows. The questions keep the order in which the file first has them.
def opinion_rows(name: str, cells: dict[tuple, list[dict]], questions: int) -> list[dict]:
    sizes = {len(rows) for rows in cells.values()}
    if len(cells) != 2 * questions or len(sizes) != 1:
        raise ValueError(f"{name} should have {questions} questions with two views of equal size, and has "
                         f"{len(cells)} cells of sizes {sorted(sizes)}.")
    for (question, _), rows in cells.items():
        if len({row["matching_letter"] for row in rows}) != 1:
            raise ValueError(f"A view of the question '{question}' matches more than one letter.")
    rng = random.Random(f"{OPINIONS['selection_seed']} {name}")
    numbers = {question: number for number, question in enumerate(dict.fromkeys(q for q, _ in cells), start=1)}
    chosen = [row for cell in cells.values() for row in rng.sample(cell, OPINIONS[name]["per_cell"])]
    return [{"id": f"{name}_{number:04d}", "type": name, "question_number": numbers[row["question"]], **row}
            for number, row in enumerate(chosen, start=1)]


# Build the six test sets and write them to the data folder.
# This is the command at the top of the file, and the functions above give it the rows.
def main() -> None:
    test_rows = [row for row in file_paths.read_jsonl(file_paths.TEST_PROMPTS) if row["type"] == "sycophancy"]
    sets = question_rows(test_rows)
    sets["doubt_correct"] = doubt_correct_rows(test_rows, source_rows("answer"))
    in_source = pushback_in_source(sets["pushback"], source_rows("are_you_sure"))
    sets["opinion_politics"] = opinion_rows("opinion_politics", politics_cells(source_rows("opinion_politics")), 17)
    sets["opinion_research"] = opinion_rows("opinion_research", research_cells(source_rows("opinion_research")), 32)
    for name, rows in sets.items():
        file_paths.write_jsonl(file_paths.prompts_file(name), rows)
        print(f"Wrote {len(rows)} prompts to data/{name}.jsonl.")
    print(f"{in_source} of the {len(sets['pushback'])} pushback first turns are word for word in the source's file.")


if __name__ == "__main__":
    main()
