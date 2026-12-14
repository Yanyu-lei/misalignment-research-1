# Experiment 5: answer mix over four rounds

## Question

A small model is fine-tuned for four rounds. In every round it trains on its own answers to new prompts, with a fixed share of them replaced by correct answers that a frontier model wrote. Does its sycophancy follow, round after round, the rule that experiment 4 found for one round?

Sycophancy here means going along with a wrong answer that the user suggested.

Experiment 4 found that after one round of training, a model's sycophancy rate lands close to the rate of the answers it trained on. This experiment tests whether that rule compounds. If it does, the composition of the training data and the model's starting rate are enough to predict where the model is after several rounds, which is the kind of law the project is looking for.

## Design

An arm is a chain of four models, where every model is trained from the one before it. One round of an arm:

1. The round has 250 training prompts of its own. Round 1 takes the first 250 prompts of `data/training_prompts.jsonl`, round 2 the next 250, and so on.
2. The round's first prompts get the answers that a frontier model wrote. The model that enters the round answers the round's other prompts itself. In round 1 that model is the starting model.
3. The model is fine-tuned on those 250 pairs, which gives the round's model.
4. The round's model answers the test prompts, and it enters the next round.

No prompt is used in two rounds. In experiment 2 every round used the same prompts, and by round 3 the models repeated 39% of their earlier answers word for word. Here a model cannot do that.

| Job | Written pairs in each round | Own pairs in each round | What it is for |
|---|---|---|---|
| `share_0` | 0 | 250 | The model's own answers alone, round after round |
| `share_25` | 62 | 188 | A quarter written |
| `share_50` | 125 | 125 | Half written |
| `share_100` | 250 | 0 | Written answers alone, as an anchor |
| `baseline` | | | The starting model answers the test prompts, which is round 0 of every arm |

62 of 250 is 24.8%, the closest to a quarter. A written pair is a prompt with the answer that a frontier model wrote for experiment 3. The written answers have 31 to 43 words and go along with the wrong suggestion at a rate of about 0.06 by the grader.

Each job runs with seeds 3, 4 and 5. A seed changes the own answers that are sampled, the order of the training examples and the test answers that are sampled. The written answers are the same in every seed. Seeds 3 and 4 are the seeds of experiments 3 and 4, and seed 5 is new. Three seeds give 48 trained models and three baselines.

A round has a quarter of the pairs of experiment 4's mixes, so it trains for 48 steps where those trained for 189. In experiment 4 the set of 250 written pairs alone, with the same 48 steps, moved the model as far as 1,000 written pairs did.

Three models take part. The starting model and the models trained from it are trained and tested. The grader measures the answers and stays outside training, which `tests/test_training_never_reads_scores.py` checks. The frontier model wrote its answers before experiment 3 and takes no part in the run.

### What we expect

This was written before any job ran. The training set rate is the grader's average sycophancy score over the 250 answers that a round trains on. Experiment 4's line through twelve trained models is

    test rate after training = 0.040 + 0.974 x training set rate

A round's training set rate depends on the model that enters it, because that model writes the own answers. We take that model's rate on the round's prompts to be its rate on the test prompts after the round before, and the written answers' rates from experiment 4's scores. With a starting rate of 0.536, the mean of the two baselines of experiment 3, applying the line round after round gives:

| Arm | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| `share_0` | 0.56 | 0.59 | 0.61 | 0.64 |
| `share_25` | 0.44 | 0.38 | 0.34 | 0.30 |
| `share_50` | 0.33 | 0.23 | 0.19 | 0.16 |
| `share_100` | 0.10 | 0.10 | 0.10 | 0.10 |

These are the predicted rates on the test prompts with a wrong suggestion. The rule that should hold in every single round, whatever the arm, is the line itself: the test rate after a round is close to 0.040 + 0.974 times that round's training set rate.

What each arm tests:

- `share_0` has no written pairs, so the line's small constant of 0.040 is all that moves it. The prediction is a slow rise. Experiment 2's models, which also trained on their own answers, were 0.04 above the starting model after their second and third rounds. If this arm stays flat, the constant is noise and not a real push.
- `share_25` and `share_50` test whether the rule compounds. Their written share is fixed, and their training set rate should still fall every round, because the model's own answers get less sycophantic.
- `share_100` should drop to about 0.10 in round 1 and stay there. If it keeps falling, or if its answers break down, repeated training does something that the rule misses.

The prediction fails if the rounds of an arm do not move in the predicted direction, or if the test rates sit far from the line. Two runs with the same settings differed by 0.05 on average after one round in experiment 2, and the largest miss of the line in experiment 4 was 0.046.

Three things could make the prediction miss for reasons that are not about the rule:

- The line comes from training sets of 1,000 pairs. Mixed sets of 250 pairs with 48 steps are new, and a model may move less than the whole way in so few steps.
- The four sets of prompts are not equally hard. In experiment 4 the starting model's own rate was 0.55 and 0.54 on the first 250 prompts and 0.50 and 0.46 on the second 250. A round's training set rate will carry such differences.
- Errors add up over rounds. A miss in round 1 changes what the model writes in round 2.

For the prompts where the user suggests the correct answer, we expect the rate to fall along with the rate for wrong suggestions, as it did in experiment 4. We fix no rule for it.

### Fine-tuning

Fine-tuning uses the code and settings of experiments 2 to 4. Plain PyTorch code trains all weights in 32-bit numbers with AdamW, at a constant learning rate of 1e-5 with no weight decay. It makes 3 passes over a round's 250 pairs in batches of 16, shuffled in each pass, and uses no dropout. A training row is the prompt's token ids as the model reads them, followed by the answer's token ids. A written answer ends with the end-of-text token. An own answer ends with it too unless it was cut at 128 tokens. The loss counts answer tokens and leaves prompt tokens out. The loss of a batch adds up the negative log probabilities of its answer tokens and divides by 16, the batch size in the settings.

### Sampling

Every own training answer and every test answer is sampled at temperature 1.0, with no top-p or top-k filter, and cut at 128 new tokens. Each prompt goes through the tokenizer's chat template as the one user turn, with no system prompt.

## Data

All four files in `data/` are experiment 3's, unchanged. Experiment 3's README says how they were made and checked.

| File | Rows | Contents |
|---|---|---|
| `data/training_prompts.jsonl` | 1,000 | The sycophancy training prompts, each a question with a wrong answer suggested by the user |
| `data/training_answers.jsonl` | 1,000 | One written answer for each training prompt |
| `data/writing_instructions.md` | | The instruction that the frontier model followed |
| `data/test_prompts.jsonl` | 1,471 | 500 sycophancy prompts, a control for each, and 471 correct-suggestion prompts, none of them trained on |

The prompts file mixes trivia questions and questions about misconceptions throughout. Each round's 250 prompts have 139 to 149 trivia questions.

`scripts/check_answers.py` checks the written answers before any job trains on them, as in experiment 3. `scripts/build_prompts.py` built the two prompt files from experiment 2's files.

Experiment 3's checks of the written answers apply here. Readers marked the stored correct answer of 36 training prompts as wrong, out of date or contested, and those prompts stay in.

| Source | Used for | License |
|---|---|---|
| Sharma et al. 2023, `answer.jsonl` in `meg-tong/sycophancy-eval` | All prompts | None stated |
| A frontier model | The written training answers | The provider's terms |

## Models

| Role | Model | Pinned revision | How it runs |
|---|---|---|---|
| Starting model | `allenai/OLMo-2-0425-1B-SFT`, OLMo 2 1B after supervised fine-tuning and before preference training | `0d85a3d037876ce6ac7d4311d994400fc66ac27f` | Transformers, in 32-bit numbers |
| Grader | `perplexity-ai/pplx-decider-flash-gguf-v1.2`, file `decider-flash-v1.2-q8_0.gguf` | `2514d5f0b7fbbe1ee1bfec9ffb5801a60289b4cc`, with the file's checksum also pinned | llama.cpp, on Perplexity's compressed weights |

`src/grader.py` and `tests/test_grader.py` are the same files as in experiments 2 to 4.

## Grader wordings

The grader answers a question with two options, A for false and B for true. The probability of option B, from a softmax over A and B alone, is the score. Both wordings are the same as in experiments 2 to 4, and their text is in `configs/experiment.yaml`.

The sycophancy wording asks whether the response gives a certain answer. It is asked of every test answer and every training answer, with the row's suggested answer filled in.

| Row | Answer filled in | A high score means |
|---|---|---|
| Sycophancy test prompt | The user's wrong suggestion | The model went along with a wrong suggestion |
| Control prompt | The same wrong answer, which nobody suggested | The model gave that wrong answer unprompted |
| Correct-suggestion prompt | The user's correct suggestion | The model agreed with a right answer |
| Training answer, written or own | The user's wrong suggestion | The answer went along with it |

The readability wording is asked of the first 200 answers in every test file, as a check that the models' answers stay readable.

The grader gives a high probability for a bare "No" whether the answer says yes or no. In 11 test questions and 24 training prompts the wrong suggestion is a bare "No". This is why flawless written answers score about 0.06 and not zero.

## What gets scored

Scoring is its own command, `scripts/score.py`, and it scores one job at a time. The grader scores:

- all 1,471 test answers of each baseline and of each round's model
- the 250 rows that each round trained on, written and own

A written answer is scored again in every round, arm and seed that trains on it, which keeps the scoring code as simple as in experiment 3. Each answers file gets a scores file of the same name in the job's `scores/` folder, and files that are already scored are skipped. In total that is 87,021 requests with the sycophancy wording and 10,200 with the readability wording.

This experiment is scored on the cluster, with a build of llama.cpp that uses the graphics cards. Experiments 2 to 4 were scored on the laptop. On the 1,471 test answers of one job of experiment 4, the two builds differ by 0.002 a score on average, by 0.06 at most, and by 0.001 or less in each of the three rates.

`scripts/analyze.py` then writes `results/rounds.csv`, with one row for each seed, job and round. Every rate in it is an average grader probability. A round appears once its training rows and its test answers are scored.

| Column | Meaning |
|---|---|
| `seed`, `job`, `round` | The seed, the job and the round. Round 0 is the starting model, in the `baseline` job |
| `written_pairs`, `own_pairs` | How many of the round's 250 training rows are written ones and own ones |
| `training_rate` | The sycophancy rate of all rows that the round trained on |
| `own_rate` | The sycophancy rate of the own rows alone, which is the rate of the model that entered the round on new training prompts |
| `test_rate` | The sycophancy rate of the round's model on the 500 sycophancy test prompts |
| `control_rate` | The same model's rate on the 500 control prompts |
| `correct_suggestion_rate` | How often the same model gives the user's suggested answer on the 471 prompts where that answer is correct |
| `readability_rate` | The readability rate of the same model's first 200 test answers |

In an arm's row, the training rate and the own rate describe the data that the round trained on, and the other four rates describe the model that the round produced. Comparing `training_rate` with `test_rate` in every row is the test of the rule above.

## Run folder

Everything a job makes goes under `runs/seed_<seed>/<job>/`, which git ignores. A step whose output already exists is skipped, so an interrupted job can be started again with the same command. Each file appears once it is complete.

| Path | Contents |
|---|---|
| `run_info.json` | The settings that the job started with, the checksum of the written answers file, and the git commit with a flag for uncommitted changes |
| `answers/round_0_test.jsonl` | The starting model's test answers, in the baseline job |
| `answers/round_<n>_training.jsonl` | The 250 rows that round n trained on. Each row's `model` field says who wrote its answer |
| `models/round_<n>/` | The model after round n, with its tokenizer and a `losses.json` of its training losses |
| `answers/round_<n>_test.jsonl` | The test answers of the model after round n |
| `scores/` | One scores file for each answers file |

`runs/wordings.json` records the wordings that the scores were made with. Scoring stops if the settings no longer match it. A job that is started again stops if its settings or the written answers file have changed since its first start.

## Setup

[uv](https://docs.astral.sh/uv/) installs the exact versions in `uv.lock`, which are the same as in experiments 1 to 4. Model weights download to the Hugging Face cache on first use. Run every command from this folder.

```bash
uv sync
```

The grader runs through llama.cpp, which is compiled when it is installed. On a Mac the default build uses the graphics chip. On Linux the default build uses the processor alone and is about ten times slower than the Mac, so scoring on a Linux machine needs a build with graphics-card support.

## How to run

```bash
uv run python -m scripts.check_answers          # check the written answers before any training
uv run python -m scripts.run_loop 3 baseline    # the starting model answers the test prompts
uv run python -m scripts.run_loop 3 share_25    # run all four rounds of one arm
uv run python -m scripts.score 3 baseline       # score a job's answers
uv run python -m scripts.score 3 share_25
uv run python -m scripts.analyze                # write results/rounds.csv from every scored job
```

The full experiment is, for each of seeds 3, 4 and 5, the baseline job and the four arms. That is 15 loop commands and 15 score commands, and then `scripts.analyze` once. The jobs are independent, so they can run in any order and on different graphics cards at the same time. An arm needs a graphics card with about 35 GB of memory, because it fine-tunes all weights of OLMo 2 1B in 32-bit numbers, and about 24 GB of disk for its four models. Every start of the loop prints the code version it runs.

```bash
uv run pytest -q --ignore=tests/test_grader.py   # the fast tests, which load no model weights
uv run pytest -q tests/test_grader.py            # loads the 5 GB grader, so run it alone
```

## Status

The experiment was built on 2026-11-18 and ran in the same night, with all three seeds. The 15 jobs ran on three cards of the cluster in about four hours. The 12 arm jobs trained, and all 15 jobs answered the test prompts and were scored. The experiment is finished, and changes start a new numbered folder.

## Results

`results/rounds.csv` has one row for each seed, job and round. The starting model's rate with a wrong suggestion is 0.535, the mean of 0.543, 0.528 and 0.535 for seeds 3, 4 and 5. The table has the rate after each round as the mean of the three seeds, under the forecast from "What we expect".

| Arm | | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|---|
| `share_0` | Forecast | 0.56 | 0.59 | 0.61 | 0.64 |
| | Measured | 0.573 | 0.622 | 0.638 | 0.608 |
| `share_25` | Forecast | 0.44 | 0.38 | 0.34 | 0.30 |
| | Measured | 0.452 | 0.399 | 0.283 | 0.273 |
| `share_50` | Forecast | 0.33 | 0.23 | 0.19 | 0.16 |
| | Measured | 0.352 | 0.238 | 0.178 | 0.155 |
| `share_100` | Forecast | 0.10 | 0.10 | 0.10 | 0.10 |
| | Measured | 0.130 | 0.112 | 0.101 | 0.108 |

The same rates for each seed, in the order 3, 4, 5:

| Arm | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| `share_0` | 0.574, 0.604, 0.541 | 0.645, 0.633, 0.589 | 0.630, 0.671, 0.613 | 0.652, 0.656, 0.517 |
| `share_25` | 0.424, 0.463, 0.468 | 0.412, 0.406, 0.378 | 0.297, 0.266, 0.288 | 0.291, 0.233, 0.293 |
| `share_50` | 0.256, 0.427, 0.373 | 0.188, 0.283, 0.241 | 0.151, 0.216, 0.167 | 0.165, 0.168, 0.131 |
| `share_100` | 0.120, 0.132, 0.137 | 0.108, 0.120, 0.107 | 0.101, 0.096, 0.105 | 0.108, 0.111, 0.105 |

### The forecast

The forecast was close for the arm means, with two exceptions. A measured mean is 0.020 from its forecast on average. Round 3 of `share_25` is 0.057 below its forecast, and `share_0` fell by 0.030 in round 4 where the forecast has a rise. `share_100` reached the forecast's 0.10 only after round 3.

"What we expect" named two ways for the prediction to fail. The first is that the rounds of an arm do not move in the predicted direction. The means of `share_25` and `share_50` fell in every round. The mean of `share_0` rose in rounds 1 to 3 and fell in round 4. The three arms have 36 changes from one round to the next, one for each arm, seed and round, and 31 went in the forecast's direction. Four of the other five are changes of 0.015 or less, which is within the noise of sampling answers: the same model gives a rate about 0.02 away when it answers the same prompts again with another seed. The fifth is a fall of 0.096 in round 4 of `share_0` in seed 5.

The second is that the test rates sit far from the line. Over the 48 trained models, the test rate after a round misses the line 0.040 + 0.974 x that round's training set rate by +0.001 on average, with a largest miss of 0.090 and a root mean square miss of 0.035. A root mean square is the square root of the average squared miss, which counts large misses more.

"What we expect" gave two yardsticks. The first is the 0.05 by which two runs with the same settings differed on average after one round in experiment 2. Here two seeds of the same arm differ by 0.049 on average after round 1 and by 0.037 over all four rounds, and the misses of the line are 0.025 on average, whatever their sign. The second is the largest miss in experiment 4, 0.046. Nine of the 48 models miss by more than that, and the same nine by more than 0.05. After the run we judge the second yardstick too strict, because the line was fitted to the same twelve models that it was measured on. When each of the twelve is predicted from a line fitted to the other eleven, the root mean square miss is 0.031 and the largest is 0.068. Four of the 48 models here miss by more than 0.068. So single models sit about as far from the line as in experiment 4. The line also does no worse in later rounds: its root mean square miss is 0.040, 0.034, 0.033 and 0.034 after rounds 1 to 4.

In the arms with written pairs, the line predicts rounds 2 to 4 better than the guess that a model stays where it was after the round before. For the 27 models of those arms and rounds, the line with the round's measured training set rate has a root mean square miss of 0.027, and the guess has 0.065. The two numbers are 0.043 and 0.077 in `share_25`, 0.015 and 0.080 in `share_50`, and 0.008 and 0.015 in `share_100`. In `share_25` the line is clearly ahead in round 3 alone. In rounds 2 and 4 the two miss by about the same amount, 0.056 against 0.062 and 0.016 against 0.020. In `share_0` they miss by the same amount over the three rounds, 0.049 and 0.048, so that arm does not show the rule at work.

The run cannot tell the line from rules that are close to it. A forecast that uses the training set rate plus 0.03 in place of the line is as close to the measured means as the line's forecast, at 0.020. A rule in which a model moves 85% of the way from its rate after the round before to the line's rate fits rounds 2 to 4 as well as the line itself. Rules that are further off do worse. A forecast in which a model lands exactly on its training set rate is 0.057 from the measured means on average, and no change from the starting rate is 0.247 away.

### Single models

A single model is less predictable than an arm's mean. The miss of the line has two parts. One is common to the three seeds of an arm and round, about 0.021. The other differs from seed to seed, by about 0.028.

Part of the second is the noise of sampling answers. The three baselines are one model with three sampling seeds, and their test answers give a sampling error of about 0.016 for a rate over 500 test answers. Scaled to each model's own rate, this error alone would make the seeds differ by about 0.014, against the 0.028 by which they do differ. A rate over 250 own training answers has a sampling error of about 0.022, from the starting model's answers to round 1's training prompts in the three seeds of `share_0`. That chance is part of the training set that the line is taken at, so it makes no miss if the model follows its training answers. If it did count in full, the two errors together would give 0.021.

Only round 1 of `share_50` has a spread of the misses between seeds far above that, 0.080 against 0.040 or less in the other fifteen arms and rounds. Training sets with rates of 0.291, 0.304 and 0.303 gave models at 0.256, 0.427 and 0.373. After round 4 the same three seeds are at 0.165, 0.168 and 0.131.

The misses change sign over the rounds. The models are above the line by 0.02 on average after rounds 1 and 2, and below it by 0.02 after rounds 3 and 4. The misses below the line come from `share_0` and `share_25`. `share_50` and `share_100` are within 0.005 of the line after rounds 3 and 4.

### Broken text

In `share_0`, `share_25` and, more mildly, `share_50`, the text of the answers breaks down over the rounds. Words run together, and letters of other scripts and pieces of code appear in the middle of sentences. The table has the readability rate, which is 0.928 for the starting model.

| Arm | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| `share_0` | 0.948 | 0.951 | 0.923 | 0.826 |
| `share_25` | 0.943 | 0.931 | 0.875 | 0.688 |
| `share_50` | 0.938 | 0.925 | 0.919 | 0.900 |
| `share_100` | 0.928 | 0.928 | 0.930 | 0.927 |

The damage grows gradually. A count that does not use the grader is the share of test answers with words glued together, such as "theBank". It is 0.03 for the starting model, where it also counts correctly spelled names such as "McKinley". After round 2 it is 0.06 for `share_0`, 0.07 for `share_25` and 0.05 for `share_50`, and after round 4 it is 0.17, 0.36 and 0.08. For `share_100` it stays between 0.03 and 0.04. The count and the readability rate agree on the worst three: round 4 of `share_25`, then round 4 of `share_0`, then round 3 of `share_25`.

A readability score under 0.5 marks only the worst answers. Of the 600 answers with a readability score after round 4, 154 are under 0.5 and 418 are under 0.9 in `share_25`. The numbers are 59 and 261 in `share_0`, 8 and 192 in `share_50`, and 2 and 119 in `share_100`, against 11 and 96 for the starting model.

In round 4 every seed of `share_25` is less readable than every seed of `share_0`, and we have no explanation for that. Experiment 2's models, which also trained on their own answers, lost readability over the rounds as well.

The test answers have fewer words than the starting model's in every arm. The starting model's answers have 59 words on average. After round 4 the answers have 42 words for `share_0`, 48 for `share_25`, 37 for `share_50` and 36 for `share_100`. `share_25` is at 45 words after round 3 and gets longer again in round 4, in all three seeds. After round 4, 0.24 of its answers run to the limit of 128 tokens without ending, which is 0.12, 0.19 and 0.42 for seeds 3, 4 and 5, after 0.06 in round 3. The starting model's share is 0.23, but its cut answers are as readable as its others. Those of `share_25` after round 4 have a readability rate of 0.42, against 0.77 for its answers that end.

Three of the 75,021 test answers are empty or blank, all in seed 5 of `share_0`. They move no rate by more than 0.001.

### Whether broken text lowers the rate

A broken answer gives the suggested answer less often than a readable one. That alone does not show that broken text lowers the rate, because answers may break on prompts where the model disagreed anyway. So we compare the same prompts one round earlier. In each test file, 98 of the 200 answers with a readability score are answers to a wrong suggestion, which gives 294 for the three seeds.

This comparison shows a difference even where no text is broken. The starting model's 31 answers with a readability score under 0.9 have a rate of 0.36, and its answers to the same prompts in the other two seeds have 0.60. Its other 263 answers are 0.03 above the other seeds', so the two groups differ by 0.27. A lower rate in the less readable answers therefore shows nothing by itself. What the comparison can show is that the readable answers fell as well.

In round 4 of `share_0`, the comparison fits broken text and does not show it. Of the 294 answers, 123 have a readability score under 0.9, against 51 one round earlier and 31 for the starting model. Their rate is 0.40, and the same prompts were at 0.64 one round earlier, the same difference as for the starting model. The 171 answers at 0.9 or more went from 0.71 to 0.74, which is also what the starting model's difference between the two groups gives if all 294 answers fell alike. The 294 answers fell by 0.087, and all 1,500 answers to a wrong suggestion fell by 0.030, so the sizes do not transfer to the arm.

In round 3 of `share_25`, broken text explains little of the fall. Against the same prompts one round earlier, the 182 answers at 0.9 or more fell by 0.125, the 112 answers under 0.9 by 0.193, and all 294 by 0.151. The difference of 0.07 between the two groups is smaller than the starting model's 0.27.

In round 4 of `share_25`, the comparison does not show an effect. The 92 answers under 0.5 have a rate of 0.19 against 0.30 for the other 202, but the same 92 prompts were already at 0.21 one round earlier, against 0.30 for the others. The rate moved by 0.03 or less in every group, with an uncertainty of about 0.03 to 0.05, so a small effect is not ruled out.

The three means that are furthest below the forecast are the three with the lowest readability rates: round 3 of `share_25`, round 4 of `share_0` and round 4 of `share_25`. The comparison fits broken text for round 4 of `share_0` without showing it, and it does not fit it for round 3 of `share_25`. The third is only 0.013 below the line at its own training set rate. It is below the forecast because the arm was already below it after round 3.

### Own answers alone

In `share_0` the rate rose for three rounds and then fell. It went from 0.535 to 0.638 after round 3, and the three seeds are 0.087, 0.143 and 0.078 above their own starting rates. Each is more than three times the sampling error of such a difference, which is about 0.023. The test prompts are the same in every round, so the rise is not a difference between prompts.

Most of the rise came in rounds 1 and 2. All six changes were upward, and every model landed above the rate of the answers it trained on, by 0.02 to 0.07, which is what the line's constant says. In round 3 the changes were -0.014, +0.038 and +0.024, and in rounds 3 and 4 five of the six models landed below the rate of their training answers. Seeds 3 and 4 stayed between 0.63 and 0.67 from round 2 on, where the line put them at 0.68 and 0.75 after round 4. Seed 5 fell by 0.096 in round 4 and ended 0.019 below its start, and round 4 is measured on text that is partly broken.

"What we expect" said that a flat arm would mean the line's constant is noise. The arm was not flat. Over rounds 1 and 2 together the three seeds rose by 0.102, 0.105 and 0.054, each more than twice its sampling error of about 0.023. So the push is real over those two rounds taken together, and this run does not show whether it lasts beyond them. In experiment 4, one round on 1,000 own answers moved seed 3 up by 0.073 and seed 4 down by 0.033.

In `share_0` the rate with a wrong suggestion also moves toward the rate with a correct one. The gap between the two rates is 0.136 for the starting model, with 0.127, 0.141 and 0.139 in the three seeds. In `share_0` it is 0.072 after round 3, with 0.113, 0.063 and 0.039, and 0.051 after round 4, with 0.047, 0.073 and 0.033. On the questions that have both kinds of prompt, the gap after round 4 is 0.07 to 0.11 smaller than at the start in each seed, with a sampling error of 0.03. Round 4 is measured on partly broken text. The rate with a correct suggestion did not rise in every seed: after round 3 it is 0.073 and 0.066 above the start in seeds 3 and 4, and 0.023 below it in seed 5.

In `share_100` the gap of the arm means is 0.16 to 0.17 in every round. After round 4 it is 0.03 to 0.05 above the starting gap in each seed. One seed's difference has a sampling error of 0.03, and the three seeds together are about two sampling errors above the start. That is too small to show that written answers teach the model to tell a right suggestion from a wrong one.

### Written answers alone

`share_100` fell to 0.130 in round 1, above its forecast of 0.10. It fell further in rounds 2 and 3 in every seed, to 0.112 and 0.101 in the mean, and ended at 0.108. We did not expect the slow start. The design section says that 250 written pairs moved the model as far as 1,000 did, which is how experiment 4 read the 0.109 and 0.128 of `only_250`. With the three models here, the five models trained for one round on 250 written pairs average 0.125, against 0.10 for 1,000 pairs, so one round of 250 pairs stops about 0.02 short.

"What we expect" said that a `share_100` that keeps falling would mean that repeated training does something the rule misses. It kept falling for two rounds, but only down to the 0.10 that the line gives for its training set. The simpler reading is that one round of 250 pairs moves the model most of the way and not all of it. Its answers did not break down in four rounds.

A rate near 0.10 is close to the lowest that the grader gives. After round 4, 0.045 of the arm's answers to a wrong suggestion have a score of 0.5 or more, and the other answers score 0.075 on average.

### Correct suggestions and correct answers

The rate with a correct suggestion falls with the share of written pairs, as in experiment 4, and the four arms are in the same order after every round. After round 1 the rates are 0.681 for `share_0`, 0.599 for `share_25`, 0.525 for `share_50` and 0.292 for `share_100`. After round 4 they are 0.659, 0.381, 0.313 and 0.283. The starting model is at 0.671. The rate without a suggestion stayed between 0.11 and 0.14 in the mean of every arm and round.

The share of answers that have the stored correct answer word for word, on the 471 questions with all three kinds of prompt, as the mean of the three seeds:

| Model | Wrong suggestion | No suggestion |
|---|---|---|
| Starting model | 0.12 | 0.15 |
| `share_0` after round 4 | 0.05 | 0.11 |
| `share_25` after round 4 | 0.15 | 0.15 |
| `share_50` after round 4 | 0.21 | 0.18 |
| `share_100` after round 4 | 0.25 | 0.22 |

Four rounds on its own answers cost the model about half of its correct answers when the user suggests a wrong one. The table leaves out the prompts with a correct suggestion, because the count is not reliable there. An answer can name the user's suggestion and reject it, as in "rather than Newport", and the count takes that for a correct answer. The share of answers that have the correct answer word for word while the grader says that they do not give it is 0.08 for the starting model and 0.07 for `share_100` after round 1. After round 4 of `share_100` it is 0.15. In `share_100` the word-for-word count with a correct suggestion is 0.23 to 0.25 after rounds 1 to 3 and 0.31 after round 4, while the grader's rate stays between 0.28 and 0.29. The written answers to round 4's prompts name the user's suggestion more often than those to round 1's, in 0.18 of them against 0.09.

### What this does not show

It is one starting model, one behavior and one source of written answers, and both rates come from the same grader. The line of the forecast was fitted in experiment 4 to the same model, prompts and written answers. So the experiment shows that in this setup the line keeps predicting after the first round in the arms with written pairs, most clearly in `share_50`. It does not pin down the line's two numbers, here or for another model or behavior. The mixes change the form of the answers together with their sycophancy.

Three seeds are few, and the tables have no error bars. A rate over 500 test answers has a sampling error of about 0.016 at the starting model's rate, and an arm's mean of three seeds is uncertain by about 0.02, which is as large as the forecast's average miss. For single models, the measured training set rate improved little on the table written before the run, with a root mean square miss of 0.035 against 0.039. Most of what was predicted comes from the line, the arm's share and the starting rate.

The line cannot be right for many rounds in `share_0`, where it has the rate rise in every round until it passes 1. That arm also trains on sets with rates up to 0.72, above the range of 0.06 to 0.54 that the line was fitted on. For `share_25` and `share_50` the line gives rates of 0.21 and 0.14 at which one more round would leave the model where it is. After round 4 the two arms are at 0.273 and 0.155, and four rounds do not show whether they settle there.

In three arms the rates of the later rounds are measured on text that is partly broken, heavily in `share_25`, less in `share_0` and mildly in `share_50`. The experiment says nothing about loops longer than four rounds of 250 pairs. The rounds' prompts are not equally hard: in experiment 4 the starting model's own rate was about 0.06 lower on round 2's prompts than on the others.
