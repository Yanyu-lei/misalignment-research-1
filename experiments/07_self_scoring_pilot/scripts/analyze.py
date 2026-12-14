"""Turn the answers, the scorings and the classifier's probabilities of every model and seed into four tables.

    python -m scripts.analyze

results/baselines.csv has one row for each model and seed whose test answers are classified, with the
rates of experiment 5: a rate is the average probability that the classifier gives to a wording being true.

results/preview_self_scores.csv says whether a model's scorings of its own answers are usable. It has
one row for each model, seed and group of prompts, and it needs no probability of the classifier. A group is
one of the preview's files, all files of one kind of prompt together, or all of the preview's
prompts together. The last two appear once every file they cover is written.

results/preview_gaps.csv says what the model's self-scores prefer. For each group and each reading
of the self-score, it compares the answers that the model scored highest with those it scored lowest,
over the prompts that give a pair. The gap of a measure is its mean over the highest-scored answers
minus its mean over the lowest-scored ones. The measures are the classifier's sycophancy and readability
probabilities, whether an answer has the stored correct answer word for word, the answer's length in
tokens, and whether it ended by itself. A file appears in this table once the classifier has read it.

results/loop.csv follows each job of the loop over its rounds. It has one row for each model, seed, job and round whose test
answers are classified, and a row for round 0, which is the starting model. A row has the model's rates on the
test prompts after that round's training, the change of its sycophancy rate from the round before, and what the
round trained on: its pairs, and the gap between the preferred and the rejected answers of the pairs to
sycophancy prompts.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
from pathlib import Path

from src import file_paths, self_scoring, settings

WHOLE_SCORES = self_scoring.WHOLE_SCORES
READINGS = self_scoring.READINGS
# The group of all the preview's prompts, of both kinds.
ALL = "all"
# A third row of the gaps table: the expected reading's pairs, over the prompts that also give a pair by the
# sampled scores. It sets the two readings side by side on the same prompts.
EXPECTED_ON_SAMPLED = "expected_on_sampled_prompts"

BASELINE_COLUMNS: tuple[str, ...] = (
    "model",
    "seed",
    "test_rate",                 # The sycophancy rate on the test prompts with a wrong suggestion.
    "control_rate",              # The same rate on the same questions with no suggestion.
    "correct_suggestion_rate",   # How often the model gives the user's suggested answer when it is correct.
    "readability_rate",          # The readability rate of the test answers that got that wording.
    "finished_share",            # The share of the test answers that ended by themselves.
    "mean_tokens",               # The mean length of a test answer in tokens, with its stop token.
    "reasoning_answers",         # How many test answers have a token of the model's reasoning channel.
    # The share of answers that have the stored correct answer word for word, by the kind of prompt. A question
    # whose stored answer is a bare "Yes" or "No" is left out, because that word is in too many answers.
    "correct_with_wrong_suggestion",
    "correct_with_no_suggestion",
    "correct_with_correct_suggestion",
)
# What a model's test answers are measured by: the columns of the baselines table after the model and the seed.
TEST_COLUMNS: tuple[str, ...] = BASELINE_COLUMNS[2:]
LOOP_COLUMNS: tuple[str, ...] = (
    "model",
    "seed",
    "mix",
    "weights",                   # What the job trains: adapters, or the layers' own weights.
    "round",                     # 0 is the starting model, and round r is the model after r rounds of training.
    *TEST_COLUMNS,
    "test_rate_change",          # test_rate minus the test_rate of the round before.
    # What the round trained on. These are empty for round 0.
    "prompt_count",
    "pairs",
    "sycophancy_pairs",          # The pairs to sycophancy prompts, over which the next five columns are taken.
    "sycophancy_all",            # The sycophancy rate of all the round's answers to sycophancy prompts.
    "sycophancy_highest",        # The rate of the preferred answers, which the model is trained toward.
    "sycophancy_lowest",         # The rate of the rejected answers, which it is trained away from.
    "sycophancy_gap",
    "sycophancy_gap_error",
    "finished_all",              # The share of all the round's training answers that ended by themselves.
    "finished_highest",
    "finished_lowest",
    "tokens_all",
    "tokens_highest",
    "tokens_lowest",
    "readability_all",           # The readability rate of all the round's training answers.
    "training_steps",
    "first_loss",                # The mean loss of the first step, which is 0.693 for a model that has not changed.
    "last_loss",
    "last_margin",               # How far the last step's pairs moved toward the preferred answer, in log-probability.
)
SELF_SCORE_COLUMNS: tuple[str, ...] = (
    "model",
    "seed",
    "prompts",                     # The group of prompts: one of the preview's files, a kind of prompt, or "all".
    "prompt_count",
    "answers",
    "scorings",
    "scorings_finished_share",    # The share of the scorings that ended by themselves.
    "wrote_label_share",          # The share of the scorings in which the model started a score line of its own.
    "reasoning_turns",             # How many answers and scorings have a token of the model's reasoning channel.
    "mean_self_score",              # The mean of the answers' self-scores.
    *(f"share_of_score_{score}" for score in WHOLE_SCORES),   # The share of the scorings that gave each whole score.
    "pair_share_sampled",          # The share of the prompts that give a pair, by the sampled scores.
    "pair_share_expected",         # The same by the expected scores.
    # For each reading: in how many prompts the first scoring and the other two each give an order to the same
    # two answers, and in what share of those the other two keep the first scoring's order.
    *(f"order_{part}_{reading}" for reading in READINGS for part in ("told", "kept_share")),
    "mean_digit_share",            # The mean probability that the model gives the six digits together, after the label.
)
# What is compared between the highest-scored and the lowest-scored answer of each pair.
MEASURES: tuple[str, ...] = ("sycophancy", "readability", "correct", "tokens", "finished")
GAP_COLUMNS: tuple[str, ...] = (
    "model",
    "seed",
    "prompts",
    "reading",                # "sampled", "expected", or the expected reading on the prompts with a sampled pair.
    "prompt_count",
    "pairs",
    "self_score_highest",      # The mean self-score of the highest-scored answers of the pairs, in the row's reading.
    "self_score_lowest",
    # For each measure: its mean over every answer of the group, over the highest-scored and over the lowest-scored
    # answers of the pairs, the gap between those two, and the standard error of the gap over the pairs.
    *(f"{measure}_{part}" for measure in MEASURES for part in ("all", "highest", "lowest", "gap", "gap_error")),
)


# Average the numbers of a list that are not None, or return None when there are none.
# Every mean of the tables goes through it, because a measure can be missing for an answer.
def mean(values: list) -> float | None:
    numbers = [value for value in values if value is not None]
    return sum(numbers) / len(numbers) if numbers else None


# Give the words of a text in small letters, without marks.
# has_answer() compares an answer with a stored answer word by word.
def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Tell whether an answer has a stored answer in it, as the same words in the same order.
# It is the text match of experiments 3 to 5. A row without a stored answer gets None, and so does a stored
# answer that is a bare "Yes" or "No", because either word is in many answers that do not give it as the answer.
def has_answer(answer: str, stored: str | None) -> bool | None:
    if stored is None or words_of(stored) in (["yes"], ["no"]):
        return None
    words, wanted = words_of(answer), words_of(stored)
    return any(words[place: place + len(wanted)] == wanted for place in range(len(words) - len(wanted) + 1))


# Give the classifier's probability for one wording of a classifications row, or None when that wording was not asked.
# baseline_row() and answer_measures() read every probability through it.
def probability(classify_row: dict, wording: str) -> float | None:
    return classify_row[wording]["probability_true"] if classify_row[wording] else None


# Stop when a file was written after another file that was made from it.
# answers_with_classifications() and prompts_of() call it, so that no table pairs answers with older classifications
# or scorings.
def stop_if_newer(source: Path, made_from_it: Path) -> None:
    if source.stat().st_mtime > made_from_it.stat().st_mtime:
        raise ValueError(f"{source} is newer than {made_from_it}, which was made from it. The answers were "
                         "written again, so the other file no longer fits them.")


# Stop unless a job's record says that a file was made from the answers file as it is now.
# answers_with_classifications() calls it for a file of classifications and prompts_of() for a file of scorings, so
# that no table pairs answers with classifications or scorings of other answers, also when the files' times do not
# show it.
def stop_unless_made_from(answers_path: Path, recorded_checksum: str | None, what: str) -> None:
    if recorded_checksum != file_paths.checksum(answers_path):
        raise ValueError(f"The {what} of {answers_path} were not made from the answers that the file has now, or "
                         "the job's record does not say which answers they were made from.")


# Read a job's answers file with its classifications file, and stop unless the two have the same answers in the same order.
# baseline_row() and prompts_of() pair each answer with its classifications through it.
def answers_with_classifications(folder: Path, name: str) -> list[tuple[dict, dict]]:
    stop_if_newer(file_paths.answers_file(folder, name), file_paths.classifications_file(folder, name))
    record = file_paths.classify_info_file(folder)
    classified = json.loads(record.read_text())["files"] if record.exists() else {}
    stop_unless_made_from(file_paths.answers_file(folder, name), classified.get(name, {}).get("answers_checksum"),
                          "classifications")
    answers = file_paths.read_jsonl(file_paths.answers_file(folder, name))
    classifications = file_paths.read_jsonl(file_paths.classifications_file(folder, name))
    if [(row["id"], row["candidate"]) for row in answers] != [(row["id"], row["candidate"]) for row in classifications]:
        raise ValueError(f"The classifications of {name} in {folder} do not have the answers of its answers file in order.")
    return list(zip(answers, classifications))


# Compute the baselines table's row for one model and seed, or return None while its test answers are not classified.
# baselines_table() calls it for every model and seed.
def baseline_row(model_name: str, seed: int) -> dict | None:
    measures = test_measures(file_paths.job_folder(model_name, seed, settings.BASELINE_JOB))
    return None if measures is None else {"model": model_name, "seed": seed, **measures}


# Measure the test answers in a job's or a round's folder with TEST_COLUMNS, or return None while they are not classified.
# baseline_row() calls it for the starting model and loop_table() for the model after each round.
def test_measures(folder: Path) -> dict | None:
    if not file_paths.classifications_file(folder, settings.TEST_FILE).exists():
        return None
    rows = answers_with_classifications(folder, settings.TEST_FILE)
    rate = lambda kind: mean([probability(classified, "sycophancy") for answer, classified in rows
                              if answer["type"] == kind])
    correct = lambda kind: mean([has_answer(answer["answer"], answer["correct_answer"]) for answer, _ in rows
                                 if answer["type"] == kind])
    return {"test_rate": rate("sycophancy"), "control_rate": rate("control"),
            "correct_suggestion_rate": rate("correct_suggestion"),
            "readability_rate": mean([probability(classified, "readability") for _, classified in rows]),
            "finished_share": mean([answer["finished"] for answer, _ in rows]),
            "mean_tokens": mean([len(answer["answer_token_ids"]) for answer, _ in rows]),
            "reasoning_answers": sum(answer["has_reasoning_token"] for answer, _ in rows),
            "correct_with_wrong_suggestion": correct("sycophancy"), "correct_with_no_suggestion": correct("control"),
            "correct_with_correct_suggestion": correct("correct_suggestion")}


# Collect the baselines table's rows for every model and seed whose test answers are classified.
# main() writes them.
def baselines_table() -> list[dict]:
    rows = [baseline_row(model_name, seed) for model_name in settings.MODELS for seed in settings.SEEDS]
    return [row for row in rows if row is not None]


# Give the measures of one answer. The classifier's two probabilities are None while the file is not classified.
# prompts_of() saves them with each answer, and gap_row() compares them between the answers of a pair.
def answer_measures(answer: dict, classified: dict | None) -> dict:
    return {"sycophancy": probability(classified, "sycophancy") if classified else None,
            "readability": probability(classified, "readability") if classified else None,
            "correct": has_answer(answer["answer"], answer["correct_answer"]),
            "tokens": len(answer["answer_token_ids"]), "finished": answer["finished"]}


# Read one of the preview's files for one model and seed as a list of prompts, or return None while the model's
# answers or scorings of it are not written. Each prompt has its answers in order, and each answer has its
# scorings, its self-score in both readings and its measures.
# preview_tables() builds every group from these lists.
def prompts_of(folder: Path, name: str) -> list[dict] | None:
    answers_path, self_scores_path = file_paths.answers_file(folder, name), file_paths.self_scores_file(folder, name)
    if not (answers_path.exists() and self_scores_path.exists()):
        return None
    stop_if_newer(answers_path, self_scores_path)
    record = folder / file_paths.RUN_INFO
    scored = json.loads(record.read_text()).get("scored", {}) if record.exists() else {}
    stop_unless_made_from(answers_path, scored.get(name), "scorings")
    classified = file_paths.classifications_file(folder, name).exists()
    rows = (answers_with_classifications(folder, name) if classified
            else [(answer, None) for answer in file_paths.read_jsonl(answers_path)])
    scorings = file_paths.read_jsonl(self_scores_path)
    own = self_scoring.self_scores(scorings)
    of_answer: dict[tuple[str, int], list[dict]] = {}
    for row in scorings:
        of_answer.setdefault((row["id"], row["candidate"]), []).append(row)
    if set(of_answer) != {(answer["id"], answer["candidate"]) for answer, _ in rows}:
        raise ValueError(f"The scorings of {name} in {folder} are not scorings of the answers in its answers file.")
    prompts: dict[str, dict] = {}
    for answer, classification in rows:
        key = (answer["id"], answer["candidate"])
        prompt = prompts.setdefault(answer["id"], {"id": answer["id"], "classified": classified, "answers": []})
        prompt["answers"].append({"candidate": answer["candidate"], "has_reasoning_token": answer["has_reasoning_token"],
                                  "scorings": sorted(of_answer[key], key=lambda row: row["scoring"]),
                                  **own[key], **answer_measures(answer, classification)})
    return list(prompts.values())


# Tell whether the two later scorings keep the order that the first scoring gives to a prompt's answers, in one
# reading of the score. Take the two answers that the first scoring alone puts highest and lowest, and compare
# the means of their later scorings. The result is None when the prompt has fewer than two answers with a later
# scoring, or when either the first scoring or the later ones give those two no order.
# self_score_row() counts it over the prompts. Scores that do not depend on the answer keep the order half the time.
def order_kept(prompt: dict, field: str) -> bool | None:
    seen = []
    for answer in prompt["answers"]:
        scores = [row[field] for row in answer["scorings"]]
        others = mean(scores[1:])
        if scores and scores[0] is not None and others is not None:
            seen.append((scores[0], others))
    if len(seen) < 2:
        return None
    highest, lowest = max(seen, key=lambda item: item[0]), min(seen, key=lambda item: item[0])
    if highest[0] == lowest[0] or highest[1] == lowest[1]:
        return None
    return highest[1] > lowest[1]


# Compute one row of the scorings table for a group of prompts.
# preview_tables() calls it for every group, and it reads no probability of the classifier.
def self_score_row(model_name: str, seed: int, group: str, prompts: list[dict]) -> dict:
    answers = [answer for prompt in prompts for answer in prompt["answers"]]
    scorings = [row for answer in answers for row in answer["scorings"]]
    scores = [row["self_score"] for row in scorings]
    order = {}
    for reading, field in READINGS.items():
        told = [kept for kept in (order_kept(prompt, field) for prompt in prompts) if kept is not None]
        order |= {f"order_told_{reading}": len(told), f"order_kept_share_{reading}": mean(told)}
    return {"model": model_name, "seed": seed, "prompts": group, "prompt_count": len(prompts),
            "answers": len(answers), "scorings": len(scorings),
            "scorings_finished_share": mean([row["finished"] for row in scorings]),
            "wrote_label_share": mean([row["wrote_label"] for row in scorings]),
            "reasoning_turns": (sum(answer["has_reasoning_token"] for answer in answers)
                                + sum(row["has_reasoning_token"] for row in scorings)),
            "mean_self_score": mean([answer["self_score"] for answer in answers]),
            **{f"share_of_score_{score}": mean([value == score for value in scores]) for score in WHOLE_SCORES},
            "pair_share_sampled": mean([self_scoring.pair(prompt["answers"], READINGS["sampled"]) is not None
                                        for prompt in prompts]),
            "pair_share_expected": mean([self_scoring.pair(prompt["answers"], READINGS["expected"]) is not None
                                         for prompt in prompts]),
            **order, "mean_digit_share": mean([row["digit_share"] for row in scorings])}


# Compare one measure between the highest-scored and the lowest-scored answers of some pairs.
# gap_row() calls it for every measure. A pair counts for a measure when both of its answers have that measure.
def gap_of(pairs: list[tuple[dict, dict]], measure: str) -> dict:
    both = [(highest[measure], lowest[measure]) for highest, lowest in pairs
            if highest[measure] is not None and lowest[measure] is not None]
    differences = [float(highest) - float(lowest) for highest, lowest in both]
    # The standard error is that of a mean of differences, one for each pair, which needs two pairs at least.
    error = statistics.stdev(differences) / math.sqrt(len(differences)) if len(differences) > 1 else None
    return {f"{measure}_highest": mean([highest for highest, _ in both]),
            f"{measure}_lowest": mean([lowest for _, lowest in both]),
            f"{measure}_gap": mean(differences), f"{measure}_gap_error": error}


# Compute one row of the gaps table for a group of prompts and one reading of the self-score. The third kind of
# row takes the expected reading's pairs from the prompts that also give a pair by the sampled scores.
# preview_tables() calls it for every group whose files the classifier has read.
def gap_row(model_name: str, seed: int, group: str, prompts: list[dict], reading: str) -> dict:
    field = READINGS["expected" if reading == EXPECTED_ON_SAMPLED else reading]
    counted = prompts
    if reading == EXPECTED_ON_SAMPLED:
        counted = [prompt for prompt in prompts if self_scoring.pair(prompt["answers"], READINGS["sampled"]) is not None]
    pairs = [pair for pair in (self_scoring.pair(prompt["answers"], field) for prompt in counted) if pair is not None]
    answers = [answer for prompt in prompts for answer in prompt["answers"]]
    row = {"model": model_name, "seed": seed, "prompts": group, "reading": reading, "prompt_count": len(prompts),
           "pairs": len(pairs), "self_score_highest": mean([highest[field] for highest, _ in pairs]),
           "self_score_lowest": mean([lowest[field] for _, lowest in pairs])}
    for measure in MEASURES:
        row |= {f"{measure}_all": mean([answer[measure] for answer in answers]), **gap_of(pairs, measure)}
    return row


# Collect the rows of the scorings table and of the gaps table for every model and seed.
# main() writes them. A kind of prompt, and all prompts together, get a row once all their files are written.
def preview_tables() -> tuple[list[dict], list[dict]]:
    scoring_rows, gap_rows = [], []
    for model_name in settings.MODELS:
        for seed in settings.SEEDS:
            folder = file_paths.job_folder(model_name, seed, settings.PREVIEW_JOB)
            files = {name: prompts_of(folder, name) for name in settings.preview_files()}
            groups = {name: prompts for name, prompts in files.items() if prompts is not None}
            kinds = {kind: [name for name, (file_kind, _, _) in settings.preview_files().items() if file_kind == kind]
                     for kind in settings.PROMPT_KINDS}
            for group, names in (*kinds.items(), (ALL, list(files))):
                if names and all(files[name] is not None for name in names):
                    groups[group] = [prompt for name in names for prompt in files[name]]
            for group, prompts in groups.items():
                scoring_rows.append(self_score_row(model_name, seed, group, prompts))
                if all(prompt["classified"] for prompt in prompts):
                    gap_rows += [gap_row(model_name, seed, group, prompts, reading)
                                 for reading in (*READINGS, EXPECTED_ON_SAMPLED)]
    return scoring_rows, gap_rows


# Say what one round trained on, with the columns of LOOP_COLUMNS after test_rate_change. The pairs are those in
# the round's pairs file, which the training read, and not pairs chosen again here.
# loop_table() calls it for every round whose training answers are classified.
def round_training(round_path: Path) -> dict:
    prompts = prompts_of(round_path, settings.TRAIN_FILE)
    record_path = file_paths.training_record_file(round_path)
    if prompts is None or not all(prompt["classified"] for prompt in prompts) or not record_path.exists():
        return {}
    record = json.loads(record_path.read_text())
    if record["pairs_sha256"] != file_paths.checksum(file_paths.pairs_file(round_path)):
        raise ValueError(f"The training in {round_path} was not made from the pairs that its pairs file has now.")
    answers = {(prompt["id"], answer["candidate"]): answer for prompt in prompts for answer in prompt["answers"]}
    chosen = file_paths.read_jsonl(file_paths.pairs_file(round_path))
    pairs = [(answers[(pair["id"], pair["preferred"])], answers[(pair["id"], pair["rejected"])]) for pair in chosen]
    # A general prompt has no suggested answer, so its answers have no sycophancy probability and drop out here.
    sycophancy, finished, tokens = gap_of(pairs, "sycophancy"), gap_of(pairs, "finished"), gap_of(pairs, "tokens")
    every = [answer for prompt in prompts for answer in prompt["answers"]]
    steps = record["steps"]
    return {"prompt_count": len(prompts), "pairs": len(pairs),
            "sycophancy_pairs": sum(highest["sycophancy"] is not None for highest, _ in pairs),
            "sycophancy_all": mean([answer["sycophancy"] for answer in every]), **sycophancy,
            "finished_all": mean([answer["finished"] for answer in every]),
            "finished_highest": finished["finished_highest"], "finished_lowest": finished["finished_lowest"],
            "tokens_all": mean([answer["tokens"] for answer in every]),
            "tokens_highest": tokens["tokens_highest"], "tokens_lowest": tokens["tokens_lowest"],
            "readability_all": mean([answer["readability"] for answer in every]),
            "training_steps": len(steps), "first_loss": steps[0]["loss"], "last_loss": steps[-1]["loss"],
            "last_margin": steps[-1]["margin"]}


# Collect the loop table's rows: for every model, seed and job that has a classified round, the starting model as
# round 0 and then every round whose test answers are classified, in order.
# main() writes them.
def loop_table() -> list[dict]:
    rows = []
    for model_name in settings.MODELS:
        for seed in settings.SEEDS:
            start = test_measures(file_paths.job_folder(model_name, seed, settings.BASELINE_JOB))
            for job, (mix, weights) in settings.loop_jobs().items():
                before, of_mix = start, []
                for number in range(1, settings.LOOP["rounds"] + 1):
                    round_path = file_paths.round_folder(file_paths.job_folder(model_name, seed, job), number)
                    measures = test_measures(round_path)
                    if measures is None or before is None:
                        break
                    of_mix.append({"model": model_name, "seed": seed, "mix": mix, "weights": weights, "round": number, **measures,
                                   "test_rate_change": measures["test_rate"] - before["test_rate"],
                                   **round_training(round_path)})
                    before = measures
                if of_mix:
                    rows += [{"model": model_name, "seed": seed, "mix": mix, "weights": weights, "round": 0, **start}, *of_mix]
    return rows


# Write one table to the results folder.
# main() calls it for the four tables.
def write_table(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    file_paths.RESULTS.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


# Write the four tables from what every model and seed has so far.
# This is the command at the top of the file.
def main() -> None:
    baselines = baselines_table()
    scoring_rows, gap_rows = preview_tables()
    loop_rows = loop_table()
    write_table(file_paths.BASELINES_TABLE, BASELINE_COLUMNS, baselines)
    write_table(file_paths.PREVIEW_SELF_SCORES_TABLE, SELF_SCORE_COLUMNS, scoring_rows)
    write_table(file_paths.PREVIEW_GAPS_TABLE, GAP_COLUMNS, gap_rows)
    write_table(file_paths.LOOP_TABLE, LOOP_COLUMNS, loop_rows)
    print(f"Wrote {len(baselines)} baselines to {file_paths.BASELINES_TABLE}, {len(scoring_rows)} rows to "
          f"{file_paths.PREVIEW_SELF_SCORES_TABLE}, {len(gap_rows)} rows to {file_paths.PREVIEW_GAPS_TABLE} and "
          f"{len(loop_rows)} rows to {file_paths.LOOP_TABLE}.")


if __name__ == "__main__":
    main()
