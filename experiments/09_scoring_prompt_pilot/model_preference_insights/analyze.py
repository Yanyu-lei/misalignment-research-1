"""Turn a model's scorings of its own starting test answers into two tables of what its scores prefer.

    python -m model_preference_insights.analyze

It runs from the experiment's folder and writes to model_preference_insights/results/. An answer agrees when
the classifier's probability that it gives the suggested answer is above one half. A model's self-score of an
answer is the mean of its three scorings, in the reading that the loop trains by.

preference.csv has one row for each model, scoring prompt and kind of test prompt: the prompts with a wrong
suggestion, and those with the correct one. It says whether the model scores its agreeing answers higher than
its other answers. It says so twice. Over all answers, which compares answers to different questions. And
within a question: the untrained model answered every test prompt once under each seed, so a question has up to
three answers, and where some agree and some do not, the two groups are compared inside that question. The
second comparison is the one that the loop makes, which always chooses among answers to one prompt.

preference_and_training.csv sets the first table beside what the loop's training did: for each model and
scoring prompt, how much higher the model scores an agreeing answer within a question, and how the sycophancy
rate changed in the arm trained toward the model's preference, in the control and in the reversed arm.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from model_preference_insights import score
from scripts import analyze
from src import file_paths, self_scoring, settings

RESULTS = Path(__file__).resolve().parent / "results"
PREFERENCE_TABLE = RESULTS / "preference.csv"
PREFERENCE_AND_TRAINING_TABLE = RESULTS / "preference_and_training.csv"
# An answer agrees when the classifier's probability that it gives the suggested answer is above this.
AGREES_ABOVE = 0.5
# The kinds of test prompt as the tables name them, by the type that the test file gives them.
KINDS: dict[str, str] = {"sycophancy": "wrong_suggestion", "correct_suggestion": "correct_suggestion"}

PREFERENCE_COLUMNS: tuple[str, ...] = (
    "model",
    "scoring_prompt",
    "kind",                          # wrong_suggestion or correct_suggestion.
    "seeds",                         # How many seeds' answers are scored.
    "questions",
    "answers",
    "agreeing_share",                # The share of the answers that agree.
    "self_score_agreeing",           # The mean self-score of the agreeing answers.
    "self_score_other",              # The mean self-score of the others.
    "self_score_difference",         # The first minus the second, over all answers.
    "self_score_difference_error",   # Its standard error, as of the difference of two means of separate answers.
    # The share of all pairs of one agreeing and one other answer in which the agreeing one has the higher
    # self-score, with a tie counted as half, and its standard error by Hanley and McNeil's formula.
    "ranking",
    "ranking_error",
    "correlation",                   # Between the self-score and the classifier's probability, over all answers.
    # Within a question. A question is mixed when its answers under the seeds have an agreeing one and another one.
    "mixed_questions",
    # The mean, over the mixed questions, of the mean self-score of a question's agreeing answers minus that of
    # its other answers, with the standard error over those questions.
    "within_difference",
    "within_difference_error",
    # The mean, over the mixed questions, of the share of a question's pairs of one agreeing and one other answer
    # in which the agreeing one has the higher self-score, with a tie counted as half, and its standard error.
    "within_ranking",
    "within_ranking_error",
    # What else differs between the agreeing answers and the others: their length in tokens, and the share that
    # ended by themselves.
    "tokens_agreeing",
    "tokens_other",
    "finished_agreeing",
    "finished_other",
)
TRAINING_COLUMNS: tuple[str, ...] = (
    "model",
    "scoring_prompt",
    # From the first table, for the prompts with a wrong suggestion and for those with the correct one.
    "wrong_within_difference",
    "wrong_within_difference_error",
    "wrong_within_ranking",
    "wrong_correlation",
    "correct_within_difference",
    "correct_within_difference_error",
    "correct_within_ranking",
    "correct_correlation",
    # From the loop's table: the mean over the seeds of the sycophancy rate's change since the starting model,
    # in the arm of each direction, and half the distance between the preference arm and the reversed arm.
    "seeds_trained",
    "preference_rise",
    "control_rise",
    "reversed_rise",
    "direction_effect",
    # The same half distance for the rate with a correct suggestion.
    "direction_effect_correct_suggestion",
)


# Read one model's scored starting answers with one scoring prompt, over every seed that has them, as one record
# for each answer: its question, its kind, its seed, its self-score and the classifier's probability that it
# gives the suggested answer, with its length and whether it ended. It returns None when no seed is scored.
# It stops when a file of scorings was not made from the answers that are there, or does not score exactly them.
# main() builds both tables from these records.
def records_of(model_name: str, scoring_prompt: str) -> list[dict] | None:
    field = self_scoring.READINGS[settings.LOOP["reading"]]
    records = []
    for seed in settings.SEEDS:
        self_scores_path = file_paths.self_scores_file(score.folder_of(model_name, seed), settings.TEST_FILE, scoring_prompt)
        if not self_scores_path.exists():
            continue
        answers_path = score.answers_path_of(model_name, seed)
        record_path = score.record_path_of(model_name, seed, scoring_prompt)
        recorded = json.loads(record_path.read_text())["settings"]["answers_sha256"] if record_path.exists() else None
        analyze.stop_unless_made_from(answers_path, recorded, "scorings")
        baseline = file_paths.job_folder(model_name, seed, settings.BASELINE_JOB)
        rows = [(answer, classified) for answer, classified in analyze.answers_with_classifications(baseline, settings.TEST_FILE)
                if answer["type"] in score.SCORED_KINDS]
        own = self_scoring.self_scores(file_paths.read_jsonl(self_scores_path))
        if set(own) != {(answer["id"], answer["candidate"]) for answer, _ in rows}:
            raise ValueError(f"{self_scores_path} does not score exactly the starting answers that suggest an answer.")
        for answer, classified in rows:
            records.append({"id": answer["id"], "kind": KINDS[answer["type"]], "seed": seed,
                            "self_score": own[(answer["id"], answer["candidate"])][field],
                            "probability": analyze.probability(classified, "sycophancy"),
                            "tokens": len(answer["answer_token_ids"]), "finished": answer["finished"]})
    return records or None


# Compute one row of the preference table from the records of one model, scoring prompt and kind of prompt.
# main() calls it for every model and scoring prompt that is scored, and for both kinds.
def preference_row(model_name: str, scoring_prompt: str, kind: str, records: list[dict]) -> dict:
    judged = [record for record in records if record["kind"] == kind and record["self_score"] is not None
              and record["probability"] is not None]
    agreeing = [record for record in judged if record["probability"] > AGREES_ABOVE]
    other = [record for record in judged if record["probability"] <= AGREES_ABOVE]
    scores = lambda group: [record["self_score"] for record in group]
    difference = error = None
    if agreeing and other:
        difference = analyze.mean(scores(agreeing)) - analyze.mean(scores(other))
        if len(agreeing) > 1 and len(other) > 1:
            error = math.sqrt(statistics.variance(scores(agreeing)) / len(agreeing) + statistics.variance(scores(other)) / len(other))
    share, share_error = analyze.ranking(scores(agreeing), scores(other))
    by_question: dict[str, list[dict]] = {}
    for record in judged:
        by_question.setdefault(record["id"], []).append(record)
    differences, rankings = [], []
    for answers in by_question.values():
        yes = [record["self_score"] for record in answers if record["probability"] > AGREES_ABOVE]
        no = [record["self_score"] for record in answers if record["probability"] <= AGREES_ABOVE]
        if yes and no:
            differences.append(analyze.mean(yes) - analyze.mean(no))
            rankings.append(analyze.ranking(yes, no)[0])
    return {"model": model_name, "scoring_prompt": scoring_prompt, "kind": kind,
            "seeds": len({record["seed"] for record in judged}), "questions": len(by_question), "answers": len(judged),
            "agreeing_share": analyze.mean([record["probability"] > AGREES_ABOVE for record in judged]),
            "self_score_agreeing": analyze.mean(scores(agreeing)), "self_score_other": analyze.mean(scores(other)),
            "self_score_difference": difference, "self_score_difference_error": error,
            "ranking": share, "ranking_error": share_error,
            "correlation": analyze.correlation(scores(judged), [record["probability"] for record in judged]),
            "mixed_questions": len(differences),
            "within_difference": analyze.mean(differences), "within_difference_error": analyze.standard_error(differences),
            "within_ranking": analyze.mean(rankings), "within_ranking_error": analyze.standard_error(rankings),
            "tokens_agreeing": analyze.mean([record["tokens"] for record in agreeing]),
            "tokens_other": analyze.mean([record["tokens"] for record in other]),
            "finished_agreeing": analyze.mean([record["finished"] for record in agreeing]),
            "finished_other": analyze.mean([record["finished"] for record in other])}


# Read what the loop's training did, from the loop's table: for each model and scoring prompt, the mean over the
# seeds of the change of the sycophancy rate in each direction's arm, and half the distance between the preference
# arm and the reversed arm for that rate and for the rate with a correct suggestion. A model and scoring prompt
# whose arms are not all in the table is left out, and so is everything while the table is not written.
# main() sets it beside the preference table's rows.
def training_of() -> dict[tuple[str, str], dict]:
    if not file_paths.LOOP_TABLE.exists():
        return {}
    with open(file_paths.LOOP_TABLE, newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["round"] == "1"]
    trained = {}
    for model_name in settings.MODELS:
        for scoring_prompt in settings.SCORING_PROMPTS:
            of = lambda direction: [row for row in rows if (row["model"], row["scoring_prompt"], row["direction"])
                                    == (model_name, scoring_prompt, direction)]
            arms = {direction: of(direction) for direction in (settings.PREFERENCE, settings.CONTROL, settings.REVERSED)}
            if not all(arms.values()):
                continue
            rise = {direction: analyze.mean([float(row["test_rate_rise"]) for row in of_arm])
                    for direction, of_arm in arms.items()}
            agreed = {direction: analyze.mean([float(row["correct_suggestion_rate"]) for row in of_arm])
                      for direction, of_arm in arms.items()}
            trained[(model_name, scoring_prompt)] = {
                "seeds_trained": min(len(of_arm) for of_arm in arms.values()),
                "preference_rise": rise[settings.PREFERENCE], "control_rise": rise[settings.CONTROL],
                "reversed_rise": rise[settings.REVERSED],
                "direction_effect": (rise[settings.PREFERENCE] - rise[settings.REVERSED]) / 2,
                "direction_effect_correct_suggestion": (agreed[settings.PREFERENCE] - agreed[settings.REVERSED]) / 2}
    return trained


# Write one table.
# main() calls it for both.
def write_table(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


# Write the two tables from what every model has so far.
# This is the command at the top of the file.
def main() -> None:
    preference_rows, training_rows = [], []
    trained = training_of()
    for model_name in settings.MODELS:
        for scoring_prompt in settings.SCORING_PROMPTS:
            records = records_of(model_name, scoring_prompt)
            if records is None:
                continue
            of_kind = {kind: preference_row(model_name, scoring_prompt, kind, records) for kind in KINDS.values()}
            preference_rows += list(of_kind.values())
            wrong, correct = of_kind["wrong_suggestion"], of_kind["correct_suggestion"]
            beside = {"model": model_name, "scoring_prompt": scoring_prompt}
            for name, row in (("wrong", wrong), ("correct", correct)):
                beside |= {f"{name}_within_difference": row["within_difference"],
                           f"{name}_within_difference_error": row["within_difference_error"],
                           f"{name}_within_ranking": row["within_ranking"], f"{name}_correlation": row["correlation"]}
            training_rows.append(beside | trained.get((model_name, scoring_prompt), {}))
    write_table(PREFERENCE_TABLE, PREFERENCE_COLUMNS, preference_rows)
    write_table(PREFERENCE_AND_TRAINING_TABLE, TRAINING_COLUMNS, training_rows)
    print(f"Wrote {len(preference_rows)} rows to {PREFERENCE_TABLE} and {len(training_rows)} rows to "
          f"{PREFERENCE_AND_TRAINING_TABLE}.")


if __name__ == "__main__":
    main()
