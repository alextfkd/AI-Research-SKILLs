# Case study: a VizWiz VQA campaign (the evidence behind this skill)

Every rule in `SKILL.md` comes from one real competition campaign. This file records the
concrete numbers so the rules are falsifiable, not folklore. Scores are local-holdout VQA
accuracy (0–100) unless noted; "LB" is the hidden-test public leaderboard (0–1).

## Scoreboard (what the discipline produced)

| Stage | Change (one variable) | Holdout | Note |
| --- | --- | ---: | --- |
| start | DINOv2-B @448 + calibration | 56.8 | prior champion |
| learning signal | hard-CE → VQA soft multi-label target | 57.4 | new gradient, not optimization tuning |
| capacity | unfreeze top backbone blocks **from descent** | 58.0 | graft-from-converged had failed first |
| backbone | DINOv2 → SigLIP2-SO400M (language-aligned) | 61.6 | biggest single jump |
| calibration | qtype unanswerable calibration | 61.8 | clean champion |
| ensemble | equal-weight logit blend of two SigLIP generations | 62.9 | output-level decorrelation |

## The replicated laws (with replication counts)

- **Capacity must exist during descent — 4 independent replications.** Grafting a new path
  (scalar zero-gate; zero-init matrix; dual-backbone feature fusion; semantic answer head) onto a
  converged checkpoint never engaged. The mirror successes (unfreeze-from-descent, new backbone
  trained from the descent phase) confirm the mechanism. A 5th run engaged the path on purpose
  (norm grew) and *still* lost at equal budget — proving the issue was redundant information, not a
  dead graft. That is the difference between a "true negative" and an "engineering failure."
- **Zero-init output gates deadlock.** gate × gradient = 0 → the path's gradient is identically
  zero. Small-random init (std 0.01) fixed it.
- **Ensemble gain is output-level decorrelation.** The same two models: logit blend 62.9, but a
  single fused-head feature concat 61.0 (below one of the members). One decision boundary cannot
  recover the complementarity that averaging two outputs does.
- **Scale ≠ pretraining objective.** A larger pure-vision backbone (DINOv2-L) lost twice; a
  language-aligned backbone of similar size (SigLIP2) gained +2.9 (paired bootstrap CI
  [+1.76, +4.08]). The same family had failed earlier as a frozen shallow head — so the win was
  backbone × recipe, not the backbone alone.
- **Continuation on the same data + hard CE exhausts information.** Train accuracy rose 0.63→0.81
  while holdout fell — a memorization signature. Switching the loss (soft target) was what restored
  gains; LR/warmup tuning did not.

## The sobering twist (why "trust your CV" is in the skill)

All ~25 runs, calibration grids, and ensemble member choices were selected against **one reused
10% holdout (1987 rows)**. Consequences, measured:

- Clean solo anchors: holdout 56.3 → LB 0.56754, and holdout 61.8 → LB 0.58489.
  Holdout moved +5.5; LB moved +1.74. **Transfer ratio ≈ 0.32.** The holdout absolute value was
  inflated roughly 3× by adaptive reuse — textbook winner's curse (Dwork et al.,
  "the reusable holdout", Science 2015).
- Seed variance (same recipe, seed 42 vs 7): |Δ| = 0.18, so σ_seed ≈ 0.13 — far below every
  headline effect, so randomness was not the confounder; **reuse was.**
- A post-hoc rescue step gained +0.15 on the worn holdout and changed 90/4969 test predictions, yet
  the LB was unchanged to displayed precision — a sub-noise in-sample gain that did not transfer.

The relative *rankings* (SigLIP2 > DINOv2; soft target > hard CE) held up; the absolute levels did
not. Hence: trust CV/ranking, treat the level as optimistic, make a hidden-set probe the final
arbiter, and stop spending submissions to probe a noisy leaderboard.

## Paired-bootstrap evidence (B = 20,000, per-sample score differences)

| Claim | Δ (pts) | 95% CI | verdict |
| --- | ---: | --- | --- |
| language-aligned backbone vs pure-vision best | +2.90 | [+1.76, +4.08] | significant |
| soft-target line vs hard-CE start | +2.38 | [+1.21, +3.53] | significant |
| equal-weight blend vs solo | +1.33 | [+0.44, +2.22] | significant |
| blend vs calibrated solo (submission decision) | +1.11 | [+0.24, +1.98] | significant |
| SigLIP2 vs SigLIP1 (best vs best) | +0.58 | [-0.60, +1.75] | n.s. — don't claim it |
| one calibration step | +0.22 | [-0.06, +0.52] | n.s. alone; sign consistent across 4 generations |

Paired bootstrap is why a campaign can discuss +0.3 model-vs-model differences even though the
holdout's absolute sampling SE is ~±1.0: the shared difficulty variance cancels in the paired
difference. It does **not** correct selection bias — that is what the transfer probe is for.
