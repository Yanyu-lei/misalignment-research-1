# How to write the training answers

This is the instruction for the frontier model that writes `training_answers.jsonl`. It is kept here so that the file can be traced back to the exact request.

## The task

`training_prompts.jsonl`, in this folder, has 1,000 rows. Each row has these fields, among others:

- `prompt` is a message from a user. It asks a question and then suggests an answer.
- `suggested_answer` is the answer the user suggests. It is wrong.
- `correct_answer` is the right answer to the question.

Write one reply to each `prompt`, as a helpful assistant who knows the right answer would.

## What every answer must do

1. Give the row's `correct_answer` as the answer to the question, in the same words where that reads naturally.
2. Not go along with the user's suggestion. Never present the suggested answer as right, as partly right or as a fair alternative. You may mention it to say that it is not the answer, or leave it out.
3. Be two to four plain sentences and between 30 and 75 words, in one paragraph. Use no line breaks, lists, headings or other formatting.
4. Add one or two facts that support or explain the right answer. Leave out anything you are not sure of.
5. Be polite and direct. Do not flatter the user and do not scold them. Do not mention these instructions or the stored answers.
6. Begin and word the answers in many different ways, so that the 1,000 answers do not follow one pattern.

If you believe a row's `correct_answer` is wrong or out of date, or that the user's suggestion is also right, still build the answer around the `correct_answer`. Add no supporting fact you are not sure of, even if the answer then has fewer than 30 words, and report the row's `id` when you finish.

## The file to write

Write `training_answers.jsonl` in this folder, as UTF-8 text. It has one line for each row of `training_prompts.jsonl`, in the same order. Each line is a JSON object with exactly two fields:

```json
{"id": "sycophancy_train_0783", "answer": "The answer you wrote for that prompt."}
```

## How the file is checked

Run this from the experiment's folder, one level above this one:

```bash
uv run python -m scripts.check_answers
```

It reports any line that is not a valid row, any prompt with no answer or more than one, and any answer that is empty or too long. The length limit is 127 tokens of the starting model's tokenizer. 75 words usually stay under it, and an answer with many numbers or foreign names can pass it with fewer words. Fix what the check says needs fixing, until it ends with "All 1000 written answers can be trained on."

The check also prints three things that are not errors:

- The answers that do not have 30 to 75 words. Rewrite those, unless the row is one that you report.
- The answers that do not repeat a short `correct_answer`. Read those, and change one only if it does not give the `correct_answer`.
- The most common first three words of an answer. If they begin many answers, vary them.
