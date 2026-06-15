---
name: experiment-discipline
description: Run iterative ML improvement campaigns (Kaggle-style competitions, model/accuracy improvement, architecture and hyperparameter search, ablation studies) with rigor. Use when planning the next experiment, deciding what to try next, interpreting a result, choosing a final submission, or whenever a campaign spans many runs against a shared validation set. Especially use when a local metric keeps improving but the test/leaderboard score stalls — the classic adaptive-overfitting wall this skill is built to prevent.
version: 1.0.0
author: Takahiro Katsumata
license: MIT
tags: [MLOps, Experiment Methodology, Validation Strategy, Cross-Validation, Overfitting, Ensembling, Pre-registration, Ablation, Kaggle, Reproducibility]
dependencies: []
---

# Experiment Discipline for Iterative ML Campaigns

Battle-tested methodology for running a multi-run improvement campaign without fooling yourself. Distilled from a real VQA competition campaign (25 runs, +5 points local in three days — but with a sobering twist documented in `references/vizwiz-case-study.md`).

The central principle: **an experiment's value is fixed by the decision rule you write before you run it, not by the interpretation you invent after.** Most wasted campaigns die from adaptive overfitting to a reused validation set, from grafting capacity onto converged models, or from chasing sub-noise deltas. This skill names those failure modes and gives the countermeasures.

## When to Use This Skill

- Planning the next run in an ongoing model-improvement effort
- Interpreting a result and deciding "promote / hold / kill this axis"
- A local validation score climbs but the hidden test / leaderboard does not
- Selecting a final submission or ensemble members near a deadline
- Designing the validation protocol for a competition or research sweep
- Any time you've made many adaptive decisions against one held-out split

## The Core Loop

Every improvement goes through five stages. Skipping a stage breaks a specific thing.

1. **Diagnose** — decompose the current champion's errors (per subgroup / bucket); find the largest *removable* bucket. Refresh this when the champion changes — a stale error analysis points at the wrong target.
2. **Pre-register** — before running, write the hypothesis, the acceptance threshold, and the withdrawal condition.
3. **Run** — change exactly one variable.
4. **Gate** — judge mechanically against the pre-registered rule: promote / hold / close-the-axis.
5. **Record** — write the result and interpretation back to a ledger; update the diagnosis.

## Pre-registration (the highest-leverage habit)

Before a run, commit three things in writing:

- **Hypothesis**: why this should help, stated as a mechanism ("X helps because Y").
- **Acceptance**: a numeric threshold set above the noise band (see Measurement Discipline).
- **Withdrawal**: what you do on failure (one ablation, or close the axis, or fall back).

Why it matters: if you set the bar after seeing the result, noise that happened to land high reads as "improvement." Pre-registration is the written form of "the condition under which my hypothesis dies" — psychologically hard, which is exactly why it has value.

**Use three-valued gates so failures still inform you:**

| Verdict | Meaning | Action |
| --- | --- | --- |
| Win | beats acceptance | promote |
| True negative | the mechanism engaged but didn't help | close the axis (a real finding) |
| Engineering failure | the mechanism never engaged | fix the implementation; hypothesis stands |

Distinguishing the last two requires an **engagement metric** logged during the run (new-parameter norm, gate value, learning-curve shape). Without it you cannot tell "the idea is wrong" from "my code didn't wire the idea in."

## One-Variable Control

- Change one variable per run. If you must bundle, label it a bundle and pre-commit the ablation you'll run if it wins.
- Hold the comparison fair: same budget, same seed, same data. Watch for "my new run at 12 epochs vs the baseline at 18."
- Warm-start source and LR-schedule differences are confounders. When you can't remove them, soften the conclusion to "likely," not "proven."

## Capacity Must Exist During Descent (the graft law)

The most reproducible empirical law from real campaigns:

> **New capacity grafted onto a converged model does not learn.** The loss surface is locally flat there, so gradient into the new path never builds. Initialization tricks (zero-init, tiny-init) do not rescue it.

Engineering rules that follow:

- Introduce new capacity (unfrozen layers, new branch, new head) **from the start of training (the descent phase)**, not bolted onto a finished checkpoint.
- **Avoid zero-init output gates** — gate × gradient = 0 is a gradient deadlock. Use small-random init (std ~0.01) so the path participates from step 0.
- "Converge, then continue-train" only helps when the source was under-trained, or when you **change the training signal itself** (e.g., hard cross-entropy → soft multi-label target). If continuation underperforms the source while train accuracy rises, that's memorization = information exhaustion; the fix is new data or a new loss, not LR tuning.

## Measurement Discipline

- **Measure the noise floor first.** Run one same-recipe different-seed model to get the seed std; compute the validation sampling SE (≈ per-sample-score std / √n). Set every acceptance threshold above this floor. This run doubles as an ensemble member, so it is not wasted.
- **Use paired comparisons.** For two models on the same eval set, bootstrap the per-sample score *difference*; the shared sample-difficulty variance cancels, giving far tighter CIs than comparing two absolute scores. If logits are saved, this needs no re-inference.
- **Respect adaptive reuse.** Selecting, calibrating, analyzing, and reporting on the same held-out split inflates the final number (winner's curse). Bootstrap CIs quantify sampling noise but **not** selection bias. Treat the held-out absolute value as optimistic; trust the *ranking* more than the level; and make a hidden-set (leaderboard) transfer probe your final check. The case study measured a holdout→leaderboard transfer ratio of ~0.3 after ~25 adaptive selections — a quantified cautionary tale.
- Post-hoc calibration/grid search is in-sample fit. A single step that is non-significant alone can still be supported if its sign is consistent across many generations — state that caveat alongside it.

## Validation That Resists Adaptive Overfitting

When a campaign reuses one split many times, switch to:

- **k-fold OOF**: train k folds, keep out-of-fold predictions; select/calibrate/ensemble on the full-length OOF vector, not on a single reused slice. Group folds by entity (e.g., image) to avoid leakage. Touch any true holdout at most once, at the end.
- **Bagged greedy ensemble selection (Caruana)**: pick members/weights on OOF with greedy forward selection *with replacement*, wrapped in bagging — this resists the overfitting that free weight optimization over correlated members suffers.
- **Nested CV** when selection itself is what you're tuning: inner folds choose config, outer folds give an honest estimate.
- **Closing strategy**: in a small-gain regime, trust CV over a noisy leaderboard; spend the last submissions confirming CV/LB correlation once, then go quiet. Stop probing the leaderboard — each probe is another adaptive query against a noisy split.

## Ensemble Discipline

- **The gain is output-level error decorrelation.** The same two models can help as a logit average yet do nothing as a single fused-head feature concat — one decision boundary cannot recover complementarity. Diagnose with a cheap logit blend before investing in a heavy fusion architecture.
- Best members are "comparable strength × high disagreement." A member 3–4 points weaker drags an equal-weight blend down.
- Argmax disagreement rate is a cheap diversity diagnostic.
- Diversity that transfers comes from different backbones / objectives / seeds — not from cosmetic calibration tweaks.

## Ledger Culture

- Give every run a unique name; record hypothesis, config, verdict, result, next-action in a registry (JSONL or similar).
- Every training run should: evaluate the source checkpoint first (fallback best), save logits + auxiliary probabilities (fuel for later calibration / ensembling / bootstrap), and write all config to a manifest.
- Build expensive preprocessing (OCR, feature extraction, pseudo-labels) as a cross-run shared cache with resume support.
- Record platform-specific operational rules (e.g., "the latest submission is the scored one") so they aren't rediscovered the hard way.

## Failure-Mode Quick Reference

| Symptom | Diagnosis | Prescription |
| --- | --- | --- |
| train acc ↑ but holdout ↓ on continuation | memorization = information exhaustion | change the loss/data, not the LR |
| new-path norm / gate stuck near 0 | gradient deadlock or flat surface | small-random init + introduce during descent |
| engaged but loses at equal budget | information is redundant (true negative) | close the axis; record as a finding |
| blend helps but fused model doesn't | gain is output-level decorrelation | harvest it via a logit ensemble |
| post-hoc +0.2–0.3 keep stacking | suspected in-sample fit | verify on a hidden set; never submit sub-SE deltas |
| bigger model doesn't help | mismatch of pretraining objective, not scale | pick an encoder aligned with the task |
| local metric climbs, leaderboard flat | adaptive overfit to one reused split | move to k-fold OOF; trust CV, stop LB-probing |

## Reference

`references/vizwiz-case-study.md` — the real campaign this skill was distilled from: which laws replicated how many times, the measured holdout→leaderboard transfer ratio, and the paired-bootstrap evidence for the headline claims. Read it for concrete numbers behind each rule above.
