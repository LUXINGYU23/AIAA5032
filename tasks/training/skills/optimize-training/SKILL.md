---
name: optimize-training
description: Search four optimizer and schedule parameters under fixed training and scoring budgets.
---

Read task.json, task_implementation.py and research-method. Inspect the backend and bounds first.
For all backends, task.json exposes the dataset label and fixed_protocol (model dimensions, actual
time/step budget and scoring size). Use those frozen settings instead of implementation defaults.
Payload fields are learning_rate, weight_decay, warmup_fraction and final_lr_ratio. The CPU backend
uses AdamW learning rate; reference_cuda uses the original trainer's Muon MATRIX_LR. Their bounds
and baselines differ. Preserve architecture, tokenizer, corpus splits, seed, batch size, training
budget and checkpoint scoring. Never use train loss as validation BPB.
The CUDA evaluator is bound to one GPU UUID by the operator; agents cannot change hardware allocation.
Higher utility means lower independently read checkpoint BPB. Use controlled one-axis changes
and broader alternatives; consider warmup overhead under the fixed time/step limits. Failures
are failure observations, never zero BPB. Do not inspect holdout files or change the evaluator.
Use validate_candidate, maintain notes, and submit the requested unique batch through submit_candidates.
