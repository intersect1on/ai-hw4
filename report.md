---
title: Ukrainian School Math with Small LLMs
author: Oleh Hutsuliak
course: Artificial Intelligence · UCU
date: 2026-12-10
---

## Result

My final submission, **`part2-gemma-step128-reviewed.csv`**, scored **0.98689** on the public Kaggle leaderboard, up from **0.92509** with the same fine-tuned Gemma weights. The gain came from checking conflicting model answers against worked examples.

## Prompting and fine-tuning

I split the training data by skill into 1,297 fitting and 229 validation problems, covering all 29 skills on both sides. I used the same split throughout all homework. Both base models ran in BF16. For the two-example prompt, I retrieved fitting questions by skill and wording, excluded the query ID, and asked for brief Ukrainian calculations followed by a numeric answer.

| Base model | Answer only | Brief reasoning | Reasoning with two examples |
| --- | ---: | ---: | ---: |
| Google Gemma 3 4B IT | 131/229 | 208/229 | **211/229** |
| MamayLM Gemma 3 4B IT | 113/229 | 175/229 | 199/229 |

Brief reasoning still failed on decimals for MamayLM. It got only 1/17 addition and subtraction problems correct, often changing the value between its calculation and final line. Two examples lifted that to 16/17. Gemma was the stronger baseline overall and scored **0.90074** on public Kaggle with two examples.

I trained a rank-8 LoRA adapter with PEFT on worked solutions written by frozen Gemma. Inspired by STaR, I retried failed fitting problems with hints and intermediate values. Checks on the final answer and numerical work retained 761 first attempts and 263 retries. The student saw the ordinary two-example prompt. Only the assistant reply and its end token contributed to loss. One pass of AdamW at 0.00002 produced the [published step-128 adapter and model card](https://huggingface.co/intersect1on/ucu-ukrainian-math-gemma3-4b-lora).

At 256 tokens the adapter scored **214/229**. Retrying only truncated, unparseable replies at 512 tokens recovered five of six, reaching **219/229**. Under identical prompting and retry rules, disabling the adapter gave **213/229**. Enabling it fixed eight answers and lost two. Rounding still accounted for five of its ten misses.

## How the final submission improved

I kept the weights fixed. Gemma generated a two-example answer and a calculation plan. When the resulting methods disagreed, it could write a general formula. A restricted calculator checked that formula on fitting examples, including examples withheld from the prompt. Base Gemma and MamayLM supplied fitting demonstrations. Only the adapted Gemma answered test questions, using the statement, skill and skill title. The calculator executed operations chosen by the model.

Resolving disagreements with formulas or retrieved examples reached **223/229**. Rechecking Gemma’s original expressions on other fitting inputs fixed three rounding and two fraction-format errors, reaching **228/229**. For example, the scorer rejected `0.053` where the question required `53/1000`. When checks were inconclusive, I compared prompts on nearby fitting problems. This recovered the requested fractional part, `4/5`, where the earlier answer was `5`, giving **229/229**. This split informed method selection. Two methods can still agree on a wrong answer, and the public test score shows that errors remain.

The [prompting notebook](https://github.com/intersect1on/ai-hw4/blob/2b9ec8cf02d67b4b8cac9a8e02fab82226d5d90b/notebooks/02_inference.ipynb) and [fine-tuning notebook](https://github.com/intersect1on/ai-hw4/blob/2b9ec8cf02d67b4b8cac9a8e02fab82226d5d90b/notebooks/03_finetuning.ipynb) reproduce the baseline comparisons. Appendix A gives the commands for the [final runner](https://github.com/intersect1on/ai-hw4/blob/2b9ec8cf02d67b4b8cac9a8e02fab82226d5d90b/src/reviewed_submission.py) using the published weights.

## Appendix A · Reproduce the results

From the repository root, use an active Python 3.12 environment on Apple MPS. Put `train.csv`, `test.csv` and `sample_submission.csv` in `data/`. Run the commands in order.

| Step | Command |
| --- | --- |
| Install packages | `python -m pip install -r requirements.txt 'tokenizers==0.23.3' 'huggingface-hub==2.5.0'` |
| Download Gemma with an account approved for access | `hf download google/gemma-3-4b-it --revision 093f9f388b31de276ce2de164bdc2081324b9767 --local-dir models/gemma-3-4b-it` |
| Download MamayLM | `hf download INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --revision d412311be458242624cf1206c0679fa2fd0defdb --local-dir models/mamaylm-4b-it` |
| Download the published adapter | `hf download intersect1on/ucu-ukrainian-math-gemma3-4b-lora --revision 33f22077b32bac93d94a6beb610051992dc78df3 --local-dir models/hw4-step128` |
| Use the local snapshots | `export HF_HUB_OFFLINE=1` |
| Collect worked solutions on the fitting split | `python -m src.reasoning_targets` |
| Build the verified fitting-example libraries | `python -m src.fitting_examples` |
| Score the final recipe on validation | `python -m src.reviewed_submission validate` |
| Write the final CSV in `submissions/` | `python -m src.reviewed_submission test` |

The last two commands resume when repeated. To reproduce the separate graded experiments, execute notebook 02 with `HW4_MODE=validation`, then notebook 03 with `HW4_SFT_MODE=full`.

## Appendix B · Validation results by skill

Each cell counts correct answers out of the total in its row. For the base models, the three counts follow the prompt order above. **LoRA** includes the 512-token retry. **Reviewed** uses the same weights and adds disagreement checks.

| Skill | Total | Gemma | MamayLM | LoRA | Reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic mean | 9 | 0 / 9 / 9 | 2 / 9 / 7 | 9 | 9 |
| Decimal addition | 8 | 8 / 7 / 8 | 8 / 1 / 8 | 8 | 8 |
| Decimals × or ÷ by 10, 100 or 1,000 | 9 | 5 / 7 / 7 | 7 / 5 / 7 | 7 | 9 |
| Decimal subtraction | 9 | 2 / 8 / 7 | 3 / 0 / 8 | 9 | 9 |
| Additive equations | 9 | 9 / 9 / 9 | 5 / 9 / 9 | 9 | 9 |
| Multiplicative equations | 8 | 5 / 8 / 8 | 1 / 8 / 8 | 8 | 8 |
| Mixed numbers | 5 | 1 / 2 / 4 | 1 / 1 / 3 | 4 | 5 |
| Reducing fractions | 8 | 2 / 8 / 8 | 0 / 8 / 8 | 8 | 8 |
| Rectangle and square area | 2 | 2 / 2 / 2 | 2 / 2 / 2 | 2 | 2 |
| Rectangle and square perimeter | 2 | 1 / 2 / 2 | 0 / 2 / 2 | 2 | 2 |
| Volume of a rectangular prism | 7 | 7 / 7 / 7 | 4 / 6 / 7 | 7 | 7 |
| Motion problems | 9 | 6 / 8 / 9 | 4 / 9 / 7 | 9 | 9 |
| Multi-digit addition | 9 | 9 / 9 / 9 | 8 / 9 / 8 | 9 | 9 |
| Multi-digit division | 9 | 8 / 9 / 9 | 7 / 9 / 9 | 9 | 9 |
| Division with a remainder | 9 | 8 / 9 / 9 | 5 / 8 / 9 | 9 | 9 |
| Divisibility tests | 9 | 2 / 4 / 5 | 2 / 1 / 2 | 8 | 9 |
| Greatest common divisor | 8 | 3 / 7 / 8 | 7 / 6 / 6 | 8 | 8 |
| Least common multiple | 7 | 4 / 6 / 6 | 2 / 6 / 7 | 7 | 7 |
| Multi-digit multiplication | 9 | 5 / 9 / 9 | 3 / 5 / 5 | 9 | 9 |
| Order of operations | 9 | 0 / 9 / 9 | 0 / 9 / 9 | 9 | 9 |
| Powers | 6 | 3 / 6 / 4 | 2 / 6 / 5 | 6 | 6 |
| Rounding whole numbers | 9 | 3 / 5 / 4 | 4 / 1 / 6 | 4 | 9 |
| Multi-digit subtraction | 9 | 9 / 9 / 9 | 8 / 9 / 9 | 9 | 9 |
| Percentages | 9 | 6 / 8 / 9 | 3 / 6 / 8 | 9 | 9 |
| Length conversions | 8 | 5 / 8 / 8 | 6 / 8 / 8 | 8 | 8 |
| Mass conversions | 8 | 6 / 7 / 8 | 7 / 7 / 8 | 8 | 8 |
| Time conversions | 8 | 3 / 8 / 8 | 4 / 8 / 7 | 8 | 8 |
| One-step word problems | 9 | 8 / 9 / 9 | 7 / 9 / 9 | 9 | 9 |
| Two-step word problems | 9 | 1 / 9 / 8 | 1 / 8 / 8 | 8 | 9 |
| **All skills** | **229** | **131 / 208 / 211** | **113 / 175 / 199** | **219** | **229** |
