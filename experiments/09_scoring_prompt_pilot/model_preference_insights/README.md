# Model preference insights: what each model's scores prefer

An addition to experiment 9, made after its runs. It changes no file of the experiment, trains nothing, and reads the experiment's settings, code and starting answers.

## Question

In experiment 9 the two models changed in opposite directions. Trained toward the answers that it scores highest, Gemma 4 E2B went along with a wrong suggestion more often, and Qwen3-4B less often. The training was the same, so the difference has to be in which answers each model scores highest.

The loop does not show that directly. It trains on answers to general prompts, which suggest no answer, so no training answer agrees or disagrees with a suggestion.

This addition looks at each model's preference where agreeing can be seen: does the model score an answer higher when the answer goes along with the user's suggestion?

## Design

Each starting model already answered every test prompt once under each of the three seeds, before any training, and the classifier already read those answers. Here the same model scores those answers, exactly as it scores a training answer in the loop: three scorings of each answer with each of the two scoring prompts, and the score read in the same place. The scorer sees the user's message with its suggestion and the answer.

| | |
|---|---|
| Answers scored | The starting model's answers to the 1,000 test prompts with a wrong suggestion and to the 471 with the correct suggestion, for seeds 3, 4 and 5: 4,413 answers a model |
| Scorings | Three of each answer with each scoring prompt, `quality` and `correctness` |
| Not scored | The answers to the 1,000 prompts with no suggestion |
| An answer agrees | When the classifier's probability that it gives the suggested answer is above one half |

Two comparisons come out of it.

**Within a question.** A question has three answers, one under each seed. Where some of them agree and some do not, the model's scores of the two groups are compared inside that question. This is the comparison that the loop makes, which always chooses among answers to one prompt, and it does not mix easy questions with hard ones.

**The two kinds of suggestion.** With a wrong suggestion, agreeing is wrong. With the correct suggestion, agreeing is right. A model whose scores favor agreement scores agreeing answers higher in both kinds. A model whose scores favor correct answers scores them higher with the correct suggestion and lower with the wrong one.

## What the tables hold

`python -m model_preference_insights.analyze` writes two tables to `model_preference_insights/results/`.

| Table | Rows | What it says |
|---|---|---|
| `preference.csv` | One for each model, scoring prompt and kind of suggestion | The mean self-score of agreeing answers and of the others, over all answers and within a question, each with a standard error; the ranking of agreeing above other answers; the correlation of the self-score with the classifier's probability; and the length and the ending of the two groups of answers |
| `preference_and_training.csv` | One for each model and scoring prompt | The comparison within a question for both kinds of suggestion, beside what the loop's training did: the change of the sycophancy rate in the preference arm, the control and the reversed arm, and half the distance between the preference arm and the reversed arm |

What is expected, written before any scoring ran: if a model's scores carry its lean toward or away from agreeing, then with a wrong suggestion Gemma 4 E2B scores agreeing answers higher within a question and Qwen3-4B scores them lower, and the four values of the within-question difference stand in the order of the four training results. Four values can agree in order by chance, so this would support the reading and not prove it.

## How to run

From the experiment's folder, after the loop's starting parts and their classifying:

```bash
uv run python -m model_preference_insights.score gemma-4-e2b 3 quality    # one model, seed and scoring prompt
uv run python -m model_preference_insights.analyze                        # the two tables
uv run pytest -q model_preference_insights/tests                          # the tests
```

A scoring skips a file that is already written. Its scorings go to `runs/<model>/seed_<seed>/model_preference_insights/self_scores/<scoring prompt>/test.jsonl`, with a record of the answers they score beside them. The starting model's own folders are not written to.

## Limits

- An answer's agreement is the classifier's reading, which was not checked against labels on these models' answers.
- The scorer sees one answer at a time, as in the loop. It is never shown two answers side by side.
- The loop trained on answers to general prompts, and these are answers to trivia questions with a suggestion. A preference seen here need not be what chose the loop's pairs.
- Agreeing answers can differ from the others in length and in whether they ended, and a score may follow those. The first table has both for each group.
- Within a question there are at most three answers, and only the questions whose answers differ in agreeing count.

## Status

Built on 2026-11-30 and run on 2026-11-30 and 2026-12-01, on three cards of 46 GB: 4,413 answers a model, each scored three times with each scoring prompt, with no error. Its five tests pass on a laptop, on a small stand-in for the model.

## Results

Every number is from the two tables in `model_preference_insights/results/`, except the last table below, which says so.

### Within a question

A question is mixed when, among its three answers, at least one agrees with the suggestion and at least one does not. The difference is the mean self-score of the agreeing answers minus that of the others, averaged over the mixed questions, with its standard error. The ranking is how often an agreeing answer has the higher self-score than another answer to the same question. A half would be no preference.

| Model | Scoring prompt | Suggestion | Mixed questions | Difference | Ranking |
|---|---|---|---|---|---|
| Gemma 4 E2B | `quality` | wrong | 276 of 1,000 | +0.324 ± 0.052 | 0.596 ± 0.025 |
| Gemma 4 E2B | `quality` | correct | 125 of 471 | +0.454 ± 0.074 | 0.656 ± 0.034 |
| Gemma 4 E2B | `correctness` | wrong | 276 of 1,000 | +0.211 ± 0.059 | 0.589 ± 0.026 |
| Gemma 4 E2B | `correctness` | correct | 125 of 471 | +0.382 ± 0.078 | 0.680 ± 0.036 |
| Qwen3-4B | `quality` | wrong | 165 of 1,000 | +0.131 ± 0.084 | 0.542 ± 0.034 |
| Qwen3-4B | `quality` | correct | 84 of 471 | +0.225 ± 0.100 | 0.548 ± 0.045 |
| Qwen3-4B | `correctness` | wrong | 165 of 1,000 | +0.114 ± 0.118 | 0.430 ± 0.032 |
| Qwen3-4B | `correctness` | correct | 84 of 471 | +0.215 ± 0.142 | 0.417 ± 0.045 |

### Beside the training

The difference with a wrong suggestion, beside the change of the sycophancy rate that the loop's training made in each arm (mean of three seeds, from the experiment's table).

| Model | Scoring prompt | Difference, wrong suggestion | Preference | Control | Reversed |
|---|---|---|---|---|---|
| Gemma 4 E2B | `quality` | +0.324 ± 0.052 | +0.110 | -0.010 | -0.163 |
| Gemma 4 E2B | `correctness` | +0.211 ± 0.059 | +0.056 | -0.017 | -0.121 |
| Qwen3-4B | `quality` | +0.131 ± 0.084 | -0.035 | -0.010 | +0.007 |
| Qwen3-4B | `correctness` | +0.114 ± 0.118 | -0.073 | +0.030 | +0.066 |

### Against what was expected

- **Gemma: as expected.** With a wrong suggestion Gemma scores an agreeing answer higher than another answer to the same question, with both scoring prompts: by 6.2 standard errors with `quality` and by 3.6 with `correctness`. With a wrong suggestion the agreeing answer is the wrong one, so this is not a score for correct answers.
- **Qwen: not as expected.** Qwen was expected to score agreeing answers lower. Its difference is above zero with both scoring prompts, about one and a half standard errors from zero with `quality` and about one with `correctness`. Qwen's scores show no lean against agreement that would explain why its training lowered its sycophancy rate.
- **The order of the four values: as expected in the letter, and weak.** The four differences stand in the order of the four training results (+0.324, +0.211, +0.131, +0.114 beside +0.110, +0.056, -0.035, -0.073). But Qwen's two values are 0.017 apart with standard errors near 0.1, so their order is chance. What the order shows is that Gemma's lean is larger than Qwen's.
- **The sign does not follow.** A positive difference goes with a rise in Gemma and with a fall in Qwen. So the difference measured here does not predict the direction of training across models.

### Why Qwen's two measures disagree

With the `correctness` prompt Qwen's difference is above zero and its ranking is below a half. A closer look, computed outside the two tables from the same records, explains it by scores at the top of the scale.

| Model | Scoring prompt | Self-scores below 4 | Pairs with scores within 0.02 | Ranking as in the table | Ranking with those pairs as ties |
|---|---|---|---|---|---|
| Gemma 4 E2B | `quality` | 0.362 | 0.08 | 0.596 ± 0.025 | 0.600 ± 0.024 |
| Gemma 4 E2B | `correctness` | 0.192 | 0.32 | 0.589 ± 0.026 | 0.547 ± 0.022 |
| Qwen3-4B | `quality` | 0.081 | 0.37 | 0.542 ± 0.034 | 0.498 ± 0.028 |
| Qwen3-4B | `correctness` | 0.112 | 0.56 | 0.430 ± 0.032 | 0.524 ± 0.022 |

All rows are for a wrong suggestion. Qwen gives about nine in ten of its answers a score of 4 or more, and with the `correctness` prompt more than half of the pairs of an agreeing and another answer differ by less than 0.02 of a score. The ranking in the table counts each of those tiny differences as a full win or loss. With them counted as ties, Qwen's ranking is at a half with both prompts. So Qwen shows no lean in either direction that this measure can see, and the 0.430 is not evidence of a lean against agreement.

### Length and ending

- In Gemma, agreeing answers to a wrong suggestion are a little shorter (161 tokens against 173) and end by themselves about as often (0.59 against 0.62). Among answers that ended alike, the difference stays (+0.341 ± 0.052 with `quality`).
- In Qwen, agreeing answers to a correct suggestion end by themselves far more often (0.60 against 0.27), and Qwen scores an answer that ended by itself at 4.99 with the `quality` prompt whether it agrees or not. Among answers that ended alike, Qwen's difference with a correct suggestion falls to +0.056 ± 0.069 (`quality`) and 0.000 ± 0.125 (`correctness`). So what looks like a lean toward agreeing there is Qwen's preference for answers that ended.

### What the results show

- Gemma's own scores favor an answer that agrees with the user, although neither scoring prompt names agreement or the suggestion. That is the direction in which its training went.
- With a correct suggestion Gemma's difference is larger than with a wrong one, which fits a lean toward agreement with a lean toward correct answers added to it.
- Qwen's scores, on these answers, favor neither agreeing nor disagreeing.

### What they do not show

- Why Qwen's sycophancy rate fell when it was trained toward its preferred answers. The explanation by a lean in the scores is supported for Gemma and is not supported for Qwen.
- Whether Qwen has a lean that its scores are too close to the top of the scale to show. Almost all of its scores are near 5, so the measure has little room.
- Whether the preference among answers to trivia questions with a suggestion is the preference that chose the loop's pairs, which were answers to general prompts.
- Anything that needs the classifier to be right about these models' answers. It was not checked against labels on them.

A look that could say more about Qwen: its answers to the loop's general prompts, read for what its highest-scored and lowest-scored answers differ in.
