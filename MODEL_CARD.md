---
base_model: google/gemma-3-4b-it
library_name: peft
license: gemma
language:
- uk
tags:
- lora
- math
---

# Ukrainian grade-5 math · Google Gemma 3 4B LoRA

This text-only adapter answers Ukrainian grade-5 math problems using two retrieved training demonstrations. It uses Google Gemma 3 4B IT at revision `093f9f388b31de276ce2de164bdc2081324b9767`. The selected step-128 adapter weights have SHA-256 `63381b354bbd68b47c1b3046293daaa47b39421582dae62bc2637f3f44ea541f`.

## Training

The fixed split contains 1,297 fitting problems and 229 validation problems across 29 skills. Frozen Gemma generated worked solutions on fitting problems, excluding the query ID from demonstration retrieval. Rejected first attempts received one retry with course hints and available intermediate values distinct from the final answer. Checks covered the final answer, presence of numerical work, available intermediate values, and selected explicit equations and inequalities. These checks can miss reasoning errors. Of the 1,024 accepted solutions, 761 came from the first attempt and 263 from the hint-assisted retry. The student received the public problem fields and two fitting-set examples. [Competition dataset](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026/)

On Apple MPS, the frozen BF16 base used rank-8 LoRA with alpha 16 on the query and value projections in the last eight language blocks (524,288 trainable parameters). Training used one shuffled pass, AdamW at 0.00002, microbatch size one, accumulation eight and seed 42. Loss covered the assistant’s worked reply and end-of-turn token.

## Decoding and evaluation

Greedy generation starts with a limit of 256 new tokens. A reply that reaches the limit with no parseable answer is regenerated from the original prompt with a limit of 512. Answers use the competition’s canonical exact-match scorer.

| Model and policy | Correct / 229 | Accuracy |
| --- | ---: | ---: |
| Step 128 with conditional retry | 219 | 95.63% |
| Adapter disabled with identical decoding | 213 | 93.01% |
| Frozen Part 1 two-example reference at 256 tokens | 211 | 92.14% |

The retry recovered five of six initial cutoffs. The selected recipe had zero invalid answers and missed five of nine rounding questions. The fixed validation split informed recipe selection.

## Reproduction

Load the pinned base with Transformers and apply this adapter with PEFT. The course repository contains the exact training pipeline, retriever, prompt, parser and retry implementation. [Training](https://github.com/intersect1on/ai-hw4/blob/main/src/finetune.py) · [Submission runner](https://github.com/intersect1on/ai-hw4/blob/main/src/gemma_submission.py)
