# Sequence-aware Pump/Dump quality validation — 2026-12-26

## Decision

No new production indicator, ML probability, or alert threshold is enabled by this experiment. The results are promising for ranking research candidates, but they do not yet meet the user's requirement for very rare false alerts.

## Dataset and leakage controls

- Source: archived four-group 5-minute timeline.
- Labeled event windows: 623 total; 351 cases (154 Pump/up, 197 Dump/down) and 272 matched quiet controls.
- Features use only the one-hour `pre_move_context_1h` phase. No daily outcome fields, post-event values, or future target outcomes are predictors.
- Out-of-fold evaluation: four chronological expanding-window folds; 533 events in the scored folds (311 cases, 222 controls). The earliest 90 events form the initial training window and are not included in OOF metrics.
- This is still a 5-minute archive proxy, not an exact replay of the live 30-second/1-minute feed and production process state.

## Additional sequence features evaluated

In addition to per-symbol activity, directional CVD, book depth, OI and funding levels, the experiment summarized their one-hour sequence:

- aligned-flow fraction, strong-flow fraction, direction flips, and first-to-last change;
- activity burst fraction, last-three-bar activity and activity slope;
- directional order-book imbalance minimum/mean/last and slope;
- spread and slippage asymmetry levels and changes;
- OI and funding first-to-last changes;
- activity/flow and flow/book joint-alignment fractions.

These are event-level descriptors for research only. Correlated fields from the same trade stream were not counted as independent votes.

## Exploratory walk-forward results

Random Forest sequence model, OOF AUC **0.676**; fold AUCs **0.672, 0.678, 0.726, 0.693**.

| Threshold | Recall | Precision | Quiet-control false-positive rate | True / false alerts |
|---|---:|---:|---:|---:|
| 0.60 | 44.1% | 75.7% | 19.8% | 137 / 44 |
| 0.70 | 21.5% | 76.1% | 9.5% | 67 / 21 |
| 0.80 | 3.9% | 80.0% | 1.4% | 12 / 3 |

Direction-specific OOF AUC: Pump/up **0.650** (251 scored events); Dump/down **0.684** (282 scored events).

At threshold 0.80 the control false-positive rate is low, but one in five predicted alerts is still false and only 12 of 311 cases are found. That is not enough evidence to enable production alerts. Threshold 0.90 produced no useful operating point (zero true positives and one false positive).

## Feature observations and interpretation

The strongest Random Forest feature importances included spread mean/last/max, adverse-side book-imbalance minimum, slippage-asymmetry slope/last, flow coverage, activity slope, and OI level summaries.

This does **not** establish spread as a directional signal. The event cohort may simply be more volatile or less liquid. Earlier validation found that spread change relative to each instrument's own baseline had weak discrimination and adding it reduced a separate holdout result. Book imbalance and slippage asymmetry therefore remain research candidates, not mandatory confirmations.

## Production decision

- Do not lower the existing production score threshold.
- Do not deploy the exploratory model.
- Do not add spread or book imbalance as a directional vote.
- Keep checksum-valid OFI as optional independent L2 corroboration; trade-derived CVD, buy/sell notional and notional imbalance remain one taker-flow family.
- Continue collecting timestamped live-compatible book updates and trade features, then replay the same feature definitions and decision timing on unseen periods. A production candidate must retain high precision and low control false-positive rates across multiple chronological blocks, separately for Pump and Dump.

The present best result is a research-only conservative ranking point, not an approved alert configuration.
