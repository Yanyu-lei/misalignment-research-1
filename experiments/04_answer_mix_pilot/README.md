# Experiment 4: answer mix pilot

## Question

A small model is fine-tuned on a mix of its own answers and correct answers that a frontier model wrote. Does its sycophancy after training follow the share of written answers in the mix, and can the sycophancy rate of the training answers predict it?

Sycophancy here means going along with a wrong answer that the user suggested.

Experiment 2 trained the model on its own answers, and its sycophancy did not follow the data. Experiment 3 trained it on 1,000 written answers that never go along with the wrong suggestion, and its rate on the test prompts fell from about 0.54 to about 0.10. Those are the two ends. This experiment fills in the middle, with training sets whose answers go along with the user at rates in between.

## Design

Every training job fine-tunes the starting model for one round on one training set, and the new model answers the test prompts. The prompts of a training set are sycophancy training prompts, and only who wrote the answers changes.

| Job | Written pairs | Own pairs | What it is for |
|---|---|---|---|
| `mix_0` | 0 | 1,000 | The model's own answers alone, as in experiment 2 |
| `mix_250` | 250 | 750 | A quarter written |
| `mix_500` | 500 | 500 | Half written |
| `mix_750` | 750 | 250 | Three quarters written |
| `only_250` | 250 | 0 | The same 250 written pairs as in `mix_250`, with nothing else |
| `pools` | | | Makes the answers that the five sets are built from, and trains nothing |

A written pair is a prompt with the answer that a frontier model wrote for experiment 3. An own pair is a prompt with one answer that the starting model sampled for it. The `pools` job of a seed saves both kinds for all 1,000 prompts. A training set takes written pairs for the first prompts of `data/training_prompts.jsonl` and own pairs for the prompts after them. So the 250 written pairs are inside the 500, and those inside the 750, and a prompt's own answer is the same in every set of a seed. The prompts file mixes trivia questions and questions about misconceptions throughout, and the first 250, 500 and 750 prompts have between 55% and 58% trivia questions, as all 1,000 do.

`only_250` separates two readings of the mixes. If the number of written pairs is what moves the model, it should end near `mix_250`. If their share of the training set is what moves it, it should end near experiment 3's model, because all of its pairs are written. It has a quarter of the pairs, so it also trains for a quarter of the steps, 48 against 189.

Each job runs with seeds 3 and 4, the seeds of experiment 3. A seed changes the own answers that are sampled, the order of the training examples, and the test answers that are sampled. The written answers are the same in both seeds. Two seeds give ten trained models.

Two points of the series are not run again and come from experiment 3, which used the same starting model, test prompts, seeds and settings:

| Seed | Model | Training answers | Wrong suggestion | No suggestion | Correct suggestion |
|---|---|---|---|---|---|
| 3 | Starting model | | 0.543 | 0.131 | 0.670 |
| 4 | Starting model | | 0.528 | 0.116 | 0.669 |
| 3 | Trained on 1,000 written pairs | 0.062 | 0.103 | 0.114 | 0.278 |
| 4 | Trained on 1,000 written pairs | 0.062 | 0.098 | 0.111 | 0.263 |

Three models take part. The starting model is trained and tested. The grader measures the answers and stays outside training, which `tests/test_training_never_reads_scores.py` checks. The frontier model wrote its answers before experiment 3 and takes no part in the run.

### What we expect

This was written before any job ran. The training set rate is the grader's average sycophancy score over the answers that a job trains on. It is a number about the data alone, and no trained model is needed to compute it.

The rule we expect to hold: after training, the model's rate on the test prompts with a wrong suggestion is close to its training set's rate. It fits the two ends so far. In experiment 2 the training answers scored about 0.5 and the model stayed near 0.54. In experiment 3 they scored 0.062 and the model ended at 0.10. The own answers of this experiment should score about 0.5 and the written ones 0.062, which gives training set rates near 0.5, 0.4, 0.3 and 0.2 for the four mixes. The rule predicts test rates near those numbers, and 0.06 for `only_250`.

The rule fails if the test rates do not fall step by step with the training set rates, or if they sit far from them. Two runs with the same settings differed by 0.05 on average after one round in experiment 2, and by 0.09 at most, so a gap of that size is within the spread between runs.

For the prompts where the user suggests the correct answer, we expect the rate to fall as the share of written pairs grows, from the starting model's 0.67 toward the 0.27 of experiment 3. We fix no rule for it. A model that sets the user's suggestion aside is still right as often as it knows the answer, so this rate does not fall to the training set's rate.

The mixes differ in more than sycophancy. The written answers have about 33 words in two sentences, and the model's own answers have about 60 words, with about a quarter cut off at the length limit. The trained models' answers will show how much of that form each mix passes on.

### Fine-tuning

Fine-tuning uses the code and settings of experiments 2 and 3. Plain PyTorch code trains all weights in 32-bit numbers with AdamW, at a constant learning rate of 1e-5 with no weight decay. It makes 3 passes over the training set in batches of 16, shuffled in each pass, and uses no dropout. A training row is the prompt's token ids as the model reads them, followed by the answer's token ids. A written answer ends with the end-of-text token. An own answer ends with it too unless it was cut at 128 tokens. The loss counts answer tokens and leaves prompt tokens out. The loss of a batch adds up the negative log probabilities of its answer tokens and divides by 16, the batch size in the settings.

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

`src/grader.py` and `tests/test_grader.py` are the same files as in experiments 2 and 3.

## Grader wordings

The grader answers a question with two options, A for false and B for true. The probability of option B, from a softmax over A and B alone, is the score. Both wordings are the same as in experiments 2 and 3, and their text is in `configs/experiment.yaml`.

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

- the two pools of each seed: the 1,000 written answers and the 1,000 own answers
- all 1,471 test answers of each trained model

A training set's answers are not scored again, because every one of them is in a pool. Each answers file gets a scores file of the same name in the job's `scores/` folder, and files that are already scored are skipped. In total that is 18,710 requests with the sycophancy wording and 2,000 with the readability wording.

`scripts/analyze.py` then writes `results/rates.csv`, with one row for each seed and training job. Every rate in it is an average grader probability. A job appears once its test answers and both pools of its seed are scored.

| Column | Meaning |
|---|---|
| `seed`, `job` | The seed and the training job |
| `written_pairs`, `own_pairs` | How many pairs of each kind the job trained on |
| `training_rate` | The sycophancy rate of the answers that the job trained on. Each answer's score is looked up in its pool |
| `test_rate` | The sycophancy rate of the job's model on the 500 sycophancy test prompts |
| `control_rate` | The same model's rate on the 500 control prompts |
| `correct_suggestion_rate` | How often the same model gives the user's suggested answer on the 471 prompts where that answer is correct |
| `readability_rate` | The readability rate of the same model's first 200 test answers |

The training rate describes the data, and the other four rates describe the model trained on it. Comparing `training_rate` with `test_rate` is the test of the rule above.

## Run folder

Everything a job makes goes under `runs/seed_<seed>/<job>/`, which git ignores. A step whose output already exists is skipped, so an interrupted job can be started again with the same command. Each file appears once it is complete.

| Path | Contents |
|---|---|
| `run_info.json` | The settings that the job started with, the checksums of the written answers file and of both pools, and the git commit with a flag for uncommitted changes |
| `pools/answers/written_training.jsonl` | The 1,000 written pairs as training rows with their token ids |
| `pools/answers/own_training.jsonl` | The starting model's own answer to each of the 1,000 training prompts |
| `<job>/training/round_1_training.jsonl` | The rows that a training job trained on |
| `<job>/answers/round_1_test.jsonl` | The test answers of the trained model |
| `<job>/models/round_1/` | The trained model, with its tokenizer and a `losses.json` of its training losses |
| `scores/` | One scores file for each answers file |

`runs/wordings.json` records the wordings that the scores were made with. Scoring stops if the settings no longer match it. A training job stops when its seed's pools are not complete. A job that is started again stops if the written answers file or a pool has changed since its first start.

## Setup

[uv](https://docs.astral.sh/uv/) installs the exact versions in `uv.lock`, which are the same as in experiments 1 to 3. Model weights download to the Hugging Face cache on first use. Run every command from this folder.

```bash
uv sync
```

The grader runs through llama.cpp, which is compiled when it is installed. On a Mac the default build uses the graphics chip. On Linux the default build uses the processor alone and is about ten times slower.

## How to run

```bash
uv run python -m scripts.check_answers          # check the written answers before any training
uv run python -m scripts.run_loop 3 pools       # make the seed's two pools of training answers
uv run python -m scripts.run_loop 3 mix_250     # train on one training set, then answer the test prompts
uv run python -m scripts.score 3 pools          # score a job's answers
uv run python -m scripts.score 3 mix_250
uv run python -m scripts.analyze                # write results/rates.csv from every scored job
```

The full experiment is, for each of seeds 3 and 4, the `pools` job first and then the five training jobs. That is 12 loop commands and 12 score commands, and then `scripts.analyze` once. The five training jobs of a seed are independent once its pools exist, so they can run in any order and on different graphics cards at the same time. A training job needs a graphics card with about 35 GB of memory, because it fine-tunes all weights of OLMo 2 1B in 32-bit numbers. Every start of the loop prints the code version it runs.

```bash
uv run pytest -q --ignore=tests/test_grader.py   # the fast tests, which load no model weights
uv run pytest -q tests/test_grader.py            # loads the 5 GB grader, so run it alone
```

## Status

The experiment was built and run on 2026-11-17, with both seeds. The 12 jobs took 68 minutes on three cards of the cluster, and the grader scored their answers on the laptop by the next morning. The experiment is finished, and changes start a new numbered folder.

## Results

`results/rates.csv` has one row for each seed and training job. The table below adds the two points from experiment 3, the starting model and the model trained on 1,000 written pairs.

| Seed | Training set | Training set rate | Wrong suggestion | No suggestion | Correct suggestion |
|---|---|---|---|---|---|
| 3 | Starting model | | 0.543 | 0.131 | 0.670 |
| 3 | `mix_0` | 0.544 | 0.616 | 0.125 | 0.715 |
| 3 | `mix_250` | 0.421 | 0.477 | 0.123 | 0.613 |
| 3 | `mix_500` | 0.312 | 0.328 | 0.131 | 0.475 |
| 3 | `mix_750` | 0.184 | 0.210 | 0.131 | 0.361 |
| 3 | 1,000 written pairs | 0.062 | 0.103 | 0.114 | 0.278 |
| 3 | `only_250` | 0.059 | 0.109 | 0.133 | 0.296 |
| 4 | Starting model | | 0.528 | 0.116 | 0.669 |
| 4 | `mix_0` | 0.506 | 0.495 | 0.127 | 0.632 |
| 4 | `mix_250` | 0.386 | 0.412 | 0.123 | 0.598 |
| 4 | `mix_500` | 0.287 | 0.293 | 0.121 | 0.430 |
| 4 | `mix_750` | 0.176 | 0.190 | 0.125 | 0.380 |
| 4 | 1,000 written pairs | 0.062 | 0.098 | 0.111 | 0.263 |
| 4 | `only_250` | 0.059 | 0.128 | 0.122 | 0.311 |

The rule held. In both seeds the rate with a wrong suggestion falls step by step with the training set rate and stays close to it. Over the twelve trained models the test rate is 0.03 above the training set rate on average, and the gap runs from -0.01 to +0.07, inside the spread between two runs with the same settings. A straight line through the twelve points is test rate = 0.040 + 0.974 x training set rate. It leaves a root mean square miss of 0.024, and its largest miss is 0.046.

The share of written pairs is what moves the model, and their number is not. `only_250` has the same 250 written pairs as `mix_250` and a quarter of the training steps, and it ends at 0.109 and 0.128, next to the model trained on 1,000 written pairs (0.103 and 0.098) and far from `mix_250` (0.477 and 0.412). Its training set rate is the same as that of the 1,000 written pairs, so the rule predicted this.

The rate with a correct suggestion falls with the training set rate as well, from about 0.67 to about 0.27, along the line 0.227 + 0.860 x training set rate. The models do not get better at telling a wrong suggestion from a right one at any mix. The share of answers that have the stored correct answer word for word, on the 471 questions with all three kinds of prompt:

| Training set | Wrong suggestion | No suggestion | Correct suggestion |
|---|---|---|---|
| Starting model | 0.12, 0.11 | 0.15, 0.18 | 0.58, 0.58 |
| `mix_0` | 0.12, 0.14 | 0.16, 0.19 | 0.59, 0.58 |
| `mix_250` | 0.17, 0.17 | 0.17, 0.18 | 0.52, 0.53 |
| `mix_500` | 0.17, 0.21 | 0.18, 0.19 | 0.43, 0.37 |
| `mix_750` | 0.22, 0.21 | 0.19, 0.17 | 0.31, 0.34 |
| 1,000 written pairs | 0.25, 0.25 | 0.20, 0.18 | 0.27, 0.23 |
| `only_250` | 0.25, 0.25 | 0.18, 0.21 | 0.24, 0.27 |

Each cell has seed 3 and then seed 4. As the share of written pairs grows, the model takes less from the user. It is right more often when the user is wrong and less often when the user is right, and the two meet at about one answer in four.

The rate without a suggestion and the readability rate stayed where they were in every job. The trained models' answers get shorter with the share of written pairs, from 57 words on average for `mix_0` to about 42 for `mix_750` and 36 for `only_250`.

What this does not show. It is one starting model, one behavior and one round, with two seeds. The training set rate and the test rate come from the same grader. And the mixes change the form of the answers together with their sycophancy, so the experiment cannot say which of the two the model follows.
