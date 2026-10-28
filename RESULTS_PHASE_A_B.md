# Phase A / Phase B Results Report

Covers the two parallel stages run before any trading logic: predictive
validation of the trade-reliability mechanism (Phase A) and feeder
validation of the documented CIGRE MV benchmark network (Phase B, Stage 1).
No trading policy has been implemented. Nothing in the existing
`src/`/`experiments/` tree was modified — everything below is new, additive
code (`src/reliability_prediction.py`, `src/grid_simulation.py`, and two new
experiment scripts).

## How to reproduce

```
python experiments/reliability_prediction_experiment.py
python experiments/grid_feeder_validation_experiment.py
```

Both run from the project root and need the two newly pinned dependencies
(`scikit-learn==1.7.2`, `pandapower==2.14.10`, now in `requirements.txt`).
The feeder run also saves `results/grid_feeder_baseline.json`.

---

## 1. Predictive-validation results (Phase A)

**Question**: given a seller's past day-window indicators, can we predict
whether their next day-window will be "good"? Label fixed before any result
was seen: `GOOD = (cancellation_rate == 0) and (accuracy >= 0.9)`, built
independently of any of the weighted-score candidates to avoid circularity.
Split is chronological, per seller (70% train / 30% test) — never a random
row split, since consecutive day-windows from the same seller are
autocorrelated.

### Synthetic archetypes (reliable / flaky / strategic_canceller, 30 days each)

n_train=60, n_test=27 transitions, label prevalence 26.7% (train) / 14.8%
(test).

| Candidate | Accuracy | AUC |
|---|---:|---:|
| Equal-weight score (≥0.5 cutoff) | 0.185 | 0.859 |
| Learned-weight score (weights re-fit on train only) | 0.259 | 0.859 |
| Persistence baseline (repeat yesterday's label) | 0.815 | 0.685 |
| Logistic regression (4 raw indicators) | 0.852 | 0.870 |
| Random forest (4 raw indicators) | 0.815 | 0.821 |

**The honest reading of this, not the flattering one**: at face value the
weighted scores look bad (18-26% accuracy, worse than a baseline predicting
"not cancelled last time, probably not this time" 81.5% of the time). But
AUC — which doesn't depend on a decision threshold — shows the weighted
scores actually rank future-good vs. future-bad sellers about as well as
logistic regression (0.859 vs. 0.870, both well above chance). **The failure
is calibration, not discrimination**: `squash()` in `reputation_v2.py`
centers every indicator at 0.5 by design, so the combined score sits near
or above 0.5 most of the time — a fine property for the score's existing
job (feeding a 0.95-threshold pricing rule), but a bad fit for a binary
decision rule against a label that's only true ~15-27% of the time. **This
matters directly for Phase B**: if trade reliability is going to gate
trades, the gating threshold must be calibrated against the actual label
prevalence/ROC curve, not fixed at the score's own midpoint — using 0.5 as
a gate would reject almost nobody.

**5-seed robustness check** (same archetypes, same `n_days=30`, 5
independent draws of `trade_simulator.py`'s existing random generator — not
new scenarios): the pattern above is stable, not a seed artifact.

| Candidate | Accuracy mean ± std (5 seeds) |
|---|---|
| Equal-weight score | 0.244 ± 0.069 |
| Learned-weight score | 0.319 ± 0.038 |
| Persistence baseline | 0.867 ± 0.030 |
| Logistic regression | 0.815 ± 0.107 |
| Random forest | 0.852 ± 0.041 |

**Scope limit, stated plainly**: this is 3 independent seller identities
(one per archetype), not 3×30=90 independent sellers — the 30 days per
archetype are one seller's trajectory, not 30 different sellers. This
validates the method's behavior under known, controlled ground truth. It is
**not** evidence about real-world predictive validity, and must not be
cited as such in the paper.

### Real-grounded data (5 house-complex buses, 7 real days)

Same bus filter the rest of the project uses (≥10 trade events): buses 3
(6 events) and 10 (2 events) dropped, buses 8 and 11 kept — 2 sellers, 7
day-windows each, **12 lagged transitions total** (n_train=8, n_test=4).

**This sample is inadequate to answer the question, and the results show
why**: train_label_balance = 0.0 — zero "good" day-windows appear in either
seller's training fold at all, so logistic regression and random forest
were correctly skipped (nothing to learn from a single-class training set).
Equal-weight, learned-weight, and persistence all predict "not good" for
every one of the 4 test points, giving 75% accuracy only because 3 of 4
actual test labels happen to be 0 — this is the base rate, not a finding.
AUC for the score-based methods is 0.167 (worse than chance, on n=4) and 0.5
for persistence (undefined in any meaningful sense — persistence never
varies its prediction here). **None of these numbers should be reported as
a result** — they're an artifact of n=12.

**Why the sample is inadequate, and what would fix it (not done here,
since this is real data and can't be synthesized)**: the real dataset
covers only 7 days per bus, and the `accuracy >= 0.9` label threshold is
rarely met even once in that window for either bus — so there's no
real-world "good day" to learn to predict yet. The smallest defensible fix
is more real trading days (even 2-3x the current window would materially
help), not lowering the label threshold after seeing it fails at 0.9 — that
would be exactly the "choose the answer that makes the result improve"
mistake we're trying to avoid elsewhere in this project. If a lower
threshold is wanted, it should be decided and fixed *before* rerunning, as
its own pre-registered choice.

**Bottom line for Phase A**: the trade-reliability score has real,
AUC-measurable predictive signal on synthetic data, but is miscalibrated as
a 0.5-threshold decision rule; real data is currently too thin (n=12
transitions, 2 sellers) to say anything about real-world predictive
validity one way or the other.

---

## 2. Feeder-validation results (Phase B, Stage 1)

Network: `pandapower.networks.create_cigre_network_mv(with_der="pv_wind")`
— published CIGRE Task Force C6.04.02 benchmark, unmodified. 15 buses, 15
lines, 2 transformers, 18 loads, 9 DER (8 PV + 1 wind), 1 slack (`ext_grid`).
Confirmed (not assumed) that the project's own 13-bus prosumer spreadsheet
has no electrical parameters of any kind — it was not touched.

**Voltage limits are a stated assumption, not a value the network object
provides**: pandapower's CIGRE MV network has no `min_vm_pu`/`max_vm_pu`
columns, so ±5% (0.95-1.05 p.u.) is adopted here as the conventional MV
steady-state band — documented in `src/grid_simulation.py`, open to revision
if a different standard is preferred.

**Baseline power flow result** (`results/grid_feeder_baseline.json`):

| Metric | Value |
|---|---|
| Converged | Yes |
| Voltage range | 0.9469 - 1.0300 p.u. |
| Voltage violations (vs. assumed 0.95-1.05 band) | 6 under, 0 over |
| Line loading | 0.0% - 61.3% (0 overloaded) |
| Transformer loading | 84.7% - 93.8% (0 overloaded) |
| Total load | 44.74 MW |
| Total DER output | 1.71 MW |

**Important warning, carried forward into every later comparison**: the
*unmodified, published* baseline already has 6 buses below the assumed 0.95
p.u. floor under full nominal load. This is a known property of the CIGRE
MV benchmark (it's designed to operate near its limits, not with headroom
to spare) — not something introduced by this project. **Any later policy
comparison must report violation counts relative to this 6-violation
baseline, never relative to zero** — a policy that still shows 5 or 6
violations may be doing nothing, not failing.

---

## 3. Proposed design for the trading-policy experiment (not yet built)

These are concrete proposals answering the review's checklist, informed by
what Phases A/B actually found — flagged for sign-off before any trading
code is written.

**Seller/buyer-to-bus mapping**: CIGRE MV's 9 DER buses (PV 3,4,5,6,8,9,10,11
+ WKA 7) become sellers/prosumers; its 18 load buses remain buyers/consumers
at their published nominal demand (not reliability-rated — only sellers are).
Each DER bus gets a trade-reliability archetype from `trade_simulator.py`
via a fixed, pre-registered round-robin (ascending bus index, cycling
reliable → flaky → strategic_canceller) — written down before any policy is
run, not chosen after seeing which assignment looks best. Real buses 8 and
11 keep their *real* trade-reliability history where bus indices coincide;
every other DER bus uses synthetic archetype history, stated explicitly as
synthetic in the results, not blended silently with the two real buses.

**How a seller's reliability affects their simulated output**: each
archetype's hourly promised/delivered ratio (already generated by
`trade_simulator.archetype_trades`) scales that bus's `sgen` active-power
output for the scenario being evaluated — an unreliable seller literally
injects less power than their nominal rating in a given snapshot, which is
what makes the comparison meaningful for a power-flow study.

**Holding demand fulfillment comparable across policies**: every scenario
reports both "energy requested" (sum of nominal/promised seller output) and
"energy delivered" (actual injected power after whatever the policy does).
Fulfillment rate = delivered/requested is reported alongside every grid
metric; no result is called an "improvement" from reduced violations alone
if fulfillment also dropped — that trade-off gets reported as a trade-off,
per §B4 of `EXPERIMENT_DESIGN_GRID_IMPACT.md`.

**Reassignment of gated-out demand (Stage 4 only)**: if a seller is gated
out by the reliability threshold, demand that would have gone to them is
offered to the nearest other seller bus with headroom, defined by a fixed
rule (seller is eligible if currently injecting below 80% of its rated
`p_mw`) — chosen by lowest current loading among eligible sellers. If no
eligible seller exists, the demand is recorded as explicitly unmet, not
dropped silently and not force-balanced.

**Metrics for the final comparison** (every policy, every scenario):
voltage violation count/magnitude (relative to the 6-violation baseline
above), line/transformer overload count and magnitude, network losses,
energy requested vs. delivered, unmet demand, transaction failure count,
wall-clock time.

**Policies**: Policy 1 baseline (no gating — the feeder as validated in
§2, with full nominal seller output), Policy 2 reliability-gated (threshold
calibrated against Phase A's ROC finding, not the naive 0.5 cutoff — exact
threshold to be fixed before running, not tuned afterward), Policy 3
reliability + grid-aware with reassignment.

**Open decision before implementation**: the reliability-gating threshold
needs a concrete value. Phase A's synthetic AUC (0.859) says the score
discriminates well at *some* threshold, but which one trades off false
gates vs. missed-bad-sellers acceptably is a policy choice, not something
the data picks for us — needs sign-off, not a silent default.
