# Reliability-Gated P2P Energy Trading: Predictive Gating, Settlement, and Grid-Impact Evaluation

**Status: full draft, Revision 1.** All numerical claims in this document
are drawn directly from the saved result artifacts listed next to them, or
from `RESULTS_PHASE_A_B.md`'s documented tables; nothing is reconstructed
from memory. Every claim is tagged with one of the evidence tiers defined
immediately below. Unresolved citation/evidence gaps are stated explicitly
where they occur rather than filled in.

## Evidence classification

Every substantive claim in this report carries one of three tags:

- **[VERIFIED]** — a property of the implementation itself, established by
  the project's test suites (568 checks across 8 suites, Stages 1-4F) and
  by a read-only audit of the Stage 4F output: deterministic behavior,
  accounting identities, invariant enforcement, power-flow correctness,
  exact reproducibility of a specific saved result.
- **[OBSERVED]** — a specific numerical result produced by running an
  experiment on this project's synthetic data and benchmark feeder:
  predictive scores, fulfillment rates, grid-metric deltas, discrimination
  counts. True of *this* synthetic population and *this* feeder; not
  asserted beyond it.
- **[NOT VALIDATED]** — anything about real prosumer behavior, real-world
  predictive validity, or real-world grid impact.

A methodological note that applies throughout: this project also contains
a *separate, non-predictive* scoring mechanism — `src/weight_optimizer.py`'s
`optimize_trade_weights`, which learns fixed weights for combining
accuracy/timeliness/cancellation/dispute into a single score describing
the window it is computed from. This is **not** the predictive gate this
report evaluates. The predictive gate (`src/reliability_gate.py`, used from
Stage 2 onward) forecasts a seller's *next* window from *past* features;
the learned-weight objective only ranks sellers within the *same* window.
Stage 2's own design decision explicitly rejected the learned-weight score
as the gating mechanism. The two are never conflated in what follows.

Finally, and stated once so it governs every later section: **passing a
test suite or a read-only audit establishes that the implementation
behaves as designed. It does not establish that the design is empirically
correct, predictively useful, or applicable outside this synthetic
population.** No [VERIFIED] claim in this report is offered as support for
an [OBSERVED] or [NOT VALIDATED] statement.

---

## 1. Introduction

### 1.1 Research problem

Peer-to-peer (P2P) energy trading lets a prosumer sell surplus generation
directly to a nearby buyer rather than only through a utility intermediary.
Because a seller can cancel, under-deliver, or mis-time a promised trade,
a reliability or reputation layer is a natural addition: it can flag
sellers whose recent behavior suggests their next trade is unlikely to be
delivered as promised, and a platform can choose to act on that signal by
withholding settlement credit, or by physically refusing the trade. Acting
on the signal, however, is not free: refusing an unreliable seller's offer
removes real generation capacity from the local grid at that moment. This
project investigates whether that tradeoff — reliability-based curtailment
versus the energy it removes — produces a measurable, threshold-sensitive
effect on grid conditions, and whether a single chosen reliability
threshold can be trusted to behave the same way across more than a
handful of hand-picked scenarios.

### 1.2 Research questions

- **RQ-A**: can a seller's past trade-reliability indicators (delivery
  accuracy, timeliness, cancellation rate, dispute rate) predict their
  *next* window's reliability, beyond a naive persistence baseline that
  simply repeats yesterday's label?
- **RQ-B**: under a strict separation between settlement bookkeeping and
  physical feasibility, does reliability-gated curtailment produce a
  measurable, direction-consistent grid-metric effect on a benchmark
  feeder — and how sensitive is that effect to (i) the gating threshold
  and (ii) the fraction of a seller's capacity that is actually subscribed
  by a buyer?

### 1.3 Objectives

1. Build and validate a predictive reliability gate (RQ-A).
2. Build and validate an allocation/settlement model in which ledger
   accounting and physical feasibility are structurally separated, never
   conflated.
3. Connect gating decisions to a standard IEEE/CIGRE benchmark power-flow
   model, so that a "grid impact" claim is backed by an actual AC
   power-flow solve, not a proxy.
4. Test threshold and subscription sensitivity at a scale large enough
   that a robustness conclusion is not drawn from one or two snapshots.

### 1.4 Claimed contributions

- **Implemented and verified** [VERIFIED]: an end-to-end, invariant-checked
  pipeline — predictive gate → gating policy → settlement ledger →
  physical dispatch → power flow — in which physical injection is a pure
  function of offered energy and the accept/reject decision, and is never
  derived from settlement credit. This structural separation, and the
  deterministic reproducibility of every stage, is itself a contribution
  independent of any specific numerical finding.
- **Experimentally demonstrated** [OBSERVED]: (i) on synthetic data, the
  predictive gate's AUC clearly exceeds a persistence baseline, though its
  raw accuracy does not (Section 4.1); (ii) threshold sensitivity that is
  completely absent on two hand-selected snapshots becomes visible — 19 of
  29 distinct days are threshold-discriminating — once the full
  evaluation population is scanned (Section 4.4); (iii) a small,
  sign-consistent grid-metric effect of curtailment, strictly scoped to
  seven reported metrics, 377 evaluated slots, one benchmark feeder, and
  this project's household-scale generation assumption (Section 4.5).
- **Explicitly not claimed** [NOT VALIDATED]: real-world predictive
  validity of trade-reliability signals; that curtailment generally
  improves or worsens grid conditions; that any finding generalizes beyond
  the CIGRE MV benchmark feeder or this archetype-based synthetic
  population; that settlement accounting or power-flow convergence
  establishes actual seller-to-buyer electrical delivery.

### 1.5 Relationship to prior work in this repository

This repository also contains a prior, separate body of work ("Phase 1"):
a Python re-implementation of a published reputation-management algorithm,
motivated by:

> Yapa, C., de Alwis, C., Wijewardhana, U., Liyanage, M., Ekanayake, J.,
> "Empowering P2P Energy Networks: A Blockchain-Based Multi-Parameter
> Reputation Management System for Grid Enhancement," *IEEE Open Access
> Journal of Power and Energy*, vol. 12, pp. 614-624, 2025.
> DOI: 10.1109/OAJPE.2025.3603938.

This citation's bibliographic record (authors, title, journal, volume,
pages, DOI) has been verified against the CrossRef DOI metadata record —
see Section 8 for the verification detail and the one remaining,
explicitly unresolved item (the paper's substantive content was not
re-read in this pass). Phase 1's own code (`src/reputation.py`,
`src/cost_model.py`) and draft papers (`paper/journal_paper.md`,
`paper/conference_paper.md`) implement that paper's consumer/prosumer
reputation equations and a cost-benefit model; **the base paper contains
neither a predictive reliability gate nor a grid-impact power-flow
simulation.** Those two components are this report's entire subject and a
novel extension beyond the base paper. Phase 1's own results are **out of
scope** for this report and are not re-presented beyond this paragraph.

---

## 2. System Overview and Methodology

This section follows the pipeline end to end — synthetic trade generation,
reliability feature extraction, predictive gate scoring, gating-policy
decision, settlement ledger, physical dispatch, power flow, grid metrics —
rather than the chronological order in which it was built. That
chronology, with each stage's exact test file and approved design
decisions, is preserved in **Appendix A** for traceability.

### 2.1 Synthetic trade generation and archetypes [VERIFIED implementation]

`src/trade_simulator.py` generates every seller's trade history from one of
three fixed archetypes — `reliable` (cancel_prob=0.02, accuracy_mean=0.97,
accuracy_std=0.05, on_time_prob=0.95), `flaky` (cancel_prob=0.15,
accuracy_mean=0.75, accuracy_std=0.18, on_time_prob=0.70), and
`strategic_canceller` (cancel_prob=0.25, accuracy_mean=0.95,
accuracy_std=0.05, on_time_prob=0.95) — via `archetype_trades(archetype,
n_days, nominal_kWh=2.0, seed)` over `DAYLIGHT_HOURS = 6..18`
(13 hours/day). At the *event* level, the simulator draws each
`(day, hour)`'s cancellation, delivery-accuracy, and on-time outcome
independently from the archetype's fixed distribution — this is a property
of the generator's code, confirmed by inspection. **This does not imply
that the resulting day-level features, labels, or gate predictions should
be treated as statistically independent across days**: they are repeated
draws from the same fixed per-bus process, and Section 6 reports a direct
empirical check of day-to-day dependence rather than assuming either
answer from this paragraph. The `nominal_kWh=2.0` choice represents a
household-scale traded energy slice, not a validated model of a bus's full
PV output; this mismatch with the CIGRE feeder's generation scale is
carried forward as a limitation throughout (Section 6).

### 2.2 Reliability feature extraction and labeling [VERIFIED implementation]

`src/reliability_prediction.py` turns a day's events into a
`SellerWindowRecord` with four features (`accuracy, timeliness,
cancellation_rate, dispute_rate`) and a binary label — a day-window is
"good" (`label=1`) iff `cancellation_rate == 0` and `accuracy >= 0.9`,
fixed before any model was fit. `build_lagged_pairs` pairs day *T*'s
features with day *T+1*'s label (predicting the *next* window), and
`time_based_split` performs a per-seller, time-ordered train/test split —
never a row-random split, because day-windows from the same seller are
assumed autocorrelated (a project-level assumption this report's own
Stage 4F diagnostic later probes directly; see Section 6).

This is also where the predictive-vs-learned-weight distinction (see
"Evidence classification" above) matters most directly: `FEATURE_COLS`
feed *both* the predictive RF gate used from Stage 2 onward *and* the
separate, non-predictive `optimize_trade_weights` objective — but only the
former is evaluated in this report.

### 2.3 Predictive reliability gate [VERIFIED implementation]

`src/reliability_gate.py` fits a `RandomForestClassifier`
(n_estimators=100, max_depth=3, random_state=0) on data pooled across five
calibration seeds, `CALIBRATION_SEEDS = (101, 102, 103, 104, 105)`, split
into a fitting fold and a threshold-selection fold via the same
`time_based_split`. The gating threshold is chosen on the
threshold-selection fold by Youden's J statistic
($J = \text{TPR} - \text{FPR}$), with ties within `1e-9` of the maximum
broken toward the *highest* threshold (a conservative, documented
convention). `positive_class_column` locates the positive-class column of
`predict_proba` defensively rather than assuming column 1.
`score_seller` requires a seller's prior-day window and raises an explicit
error rather than guessing when history is missing. This calibration
produces a single frozen threshold, $\theta^\* = 0.528117$ (exact:
0.5281167233807601), with in-sample Youden's J = 0.7286 on the
threshold-selection fold — **explicitly reported as an in-sample property
of calibration, not an independent measure of predictive performance**
(`results/stage4c_primary_comparison.json`: `threshold`, `youdens_j_insample`).

### 2.4 Settlement and allocation primitives [VERIFIED implementation]

`src/p2p_allocation.py` defines `SellerOffer`, `BuyerRequest`, and
`SettlementRecord` (the ledger identity `requested = credited + unmet` is
enforced at construction, not checked only by a test afterward), and
`allocate_seller_capacity`, a capacity-constrained settlement primitive.
Eight CIGRE MV PV buses form the eligible seller pool,
`ELIGIBLE_SELLER_BUSES = (3, 4, 5, 6, 8, 9, 10, 11)`; the ninth
distributed-generation unit, `WKA 7` (a 1.5 MW wind unit), is excluded —
confirmed roughly 150× the capacity of the smallest PV bus, too large to
represent a household-scale P2P seller (finding documented in
`REVIEW_PHASE_A_B_METHODOLOGY.md`).

### 2.5 Baseline-and-policy definitions

| Name | Definition | Role / which question it answers |
|---|---|---|
| **BVB** (Benchmark-Validation Baseline) | The unmodified, published CIGRE MV benchmark network — generation and load exactly as the benchmark publishes them | A Stage 1 sanity check confirming the benchmark network itself behaves as documented (Section 2.6). **Never used as a numerical comparator for any policy**, in any stage. |
| **MSB** (Matched-Snapshot Baseline) | The benchmark network with `sgen` values substituted by a synthetic snapshot's offered energy; no gating, no curtailment, no reassignment | The zero-policy physical reference: what would this snapshot's generation do with no reliability layer at all. |
| **Policy 0** | Gating decisions are computed (accept/reject per threshold) but **never physically enforced** — a settlement-only control | Isolates whether the *decision* alone, absent any physical consequence, changes anything. Structurally guaranteed identical decisions to Policy 2 (both call the same `make_gating_decision`). |
| **Policy 2** | Gating decisions **physically enforced**: a rejected seller's injection is curtailed to 0 | The primary treatment condition — answers RQ-B's core question via the **MSB vs. Policy 2** comparison. |
| **Policy 3** | Policy 2's identical physical dispatch, plus settlement-ledger reassignment of a rejected buyer's unmet demand to other accepted sellers' spare capacity | A settlement-side-only refinement of Policy 2. Proven a structural no-op at 100% subscription (every accepted seller's spare capacity is exactly `offered_kWh - offered_kWh = 0.0`); active only below 100% subscription. Answers whether ledger reassignment changes settlement outcomes without changing physical dispatch — it must not, by design, and this is checked, not assumed, on every evaluated slot. |

*Comparison map*: **MSB vs. Policy 2** answers RQ-B's headline grid-impact
question. **Policy 0 vs. Policy 2** isolates decision-from-curtailment.
**Policy 2 vs. Policy 3** isolates the settlement-ledger effect from the
physical effect. **BVB** never appears in any of the three comparisons
above.

### 2.6 Physical dispatch and grid representation [VERIFIED implementation]

`src/grid_simulation.py` builds the CIGRE MV benchmark via pandapower
(`pandapower.networks.create_cigre_network_mv`) and runs AC power flow
(`run_power_flow`), adding a continuous voltage-violation-magnitude metric

$$J_V = \sum_{\text{bus}} \Big[\max(0.95 - v,\,0)^2 + \max(v - 1.05,\,0)^2\Big]$$

and total-loss fields. The $\pm 5\%$ (0.95-1.05 p.u.) band is a **stated
assumption**, not a value the network object provides — pandapower's
CIGRE MV network has no `min_vm_pu`/`max_vm_pu` columns. Confirmed directly
(`results/grid_feeder_baseline.json`, the BVB check): the *unmodified,
published* benchmark already shows 6 of 15 buses below this assumed 0.95
p.u. floor under full nominal load ($v_{\min}=0.9469$,
$J_V=2.914\times10^{-5}$, total load 44.74 MW, total DER 1.71 MW,
converged) — the feeder is designed to operate near its limits, not with
voltage headroom to spare, independent of anything this project adds.

`src/grid_dispatch.py` implements the central design rule carried through
every later stage: **physical injection is a pure function of (offered
energy, accept/reject), and is never derived from settlement credit.**
`resolve_sgen_mapping` matches each eligible bus to its `sgen` row by bus
value, never by position; `compute_physical_injections_kWh` with
`decisions=None` is MSB's and Policy 0's definition (not two calls that
happen to agree — the same call); with a decision dict, an accepted bus
injects its full offer and a rejected bus injects 0.0, which Policy 2 and
Policy 3 both use. This rule exists because an earlier investigation
confirmed directly (`REVIEW_PHASE_A_B_METHODOLOGY.md`) that pandapower's
fixed-PQ loads are always fully served regardless of generation — demand-
side scaling therefore cannot represent unmet P2P demand, which is why
curtailment had to be modeled as a generation-side (sgen) effect.

---

## 3. Experimental Design Summary

### 3.1 Design map against the research questions

RQ-A is answered by Phase A (`experiments/reliability_prediction_experiment.py`)
and by the Stage 2 gate's own calibration. RQ-B is answered by Stages 1, 3,
and 4a-4f: Stage 1 establishes the ledger primitives and the MSB baseline;
Stage 3 proves and verifies the Policy 2/Policy 3 equivalence at 100%
subscription; Stage 4a-4f progressively scale the grid-impact comparison
from two hand-selected snapshots to the full evaluation population.

### 3.2 Population and snapshot strategy

The evaluation population is fixed and fully deterministic:
`src/snapshot_selection.py` generates each of the 8 eligible buses' 30-day
trajectory via `bus_seed(bus) = 50000 + bus_index` exactly once, giving
$29 \times 13 = 377$ valid `(day, hour)` slots (day 0 excluded — the gate
needs a prior-day window). Stage 4a selected only the two extreme-energy
slots (maximum and minimum-nonzero aggregate offered energy) from this
population for Stages 4b-4e. Stage 4f later scanned **all 377 slots**, a
deliberate escalation after the 2-snapshot sample was found not to exhibit
any threshold sensitivity at all (Section 4.4) — a pilot run (20
deterministically strided slots) first confirmed the full scan was
feasible and reproduced the two known snapshots exactly before the full
run was approved.

### 3.3 Threshold and subscription sensitivity design

Two sensitivity axes are tested independently, holding the other fixed at
its primary value: a threshold sweep over $\{0.3, 0.4, 0.5, 0.6, 0.7\}$ at
100% subscription (Stage 4e on 2 snapshots; Stage 4f on all 377 slots,
grouping the 5 thresholds by their resulting decision set so that Policy
2/Policy 3 and their power-flow solves are never re-run for a threshold
that produces an identical decision — see Appendix A, Stage 4f), and a
subscription-fraction sweep (100% vs. 50%) at the frozen calibrated
threshold (Stage 4d, 2 snapshots). A combined threshold×subscription×full-
population sweep was explicitly out of scope for every stage that
mentions it, and remains so here.

### 3.4 Full stage-by-stage chronology

See **Appendix A** for every stage's exact research question, method, test
file, results artifact, and final check count.

---

## 4. Results and Synthesis

### 4.1 Predictive performance [OBSERVED]

*Source of record: `RESULTS_PHASE_A_B.md`, verified by inspection against
the file and `experiments/reliability_prediction_experiment.py`; no
experiment was rerun for this report.*

On a single synthetic seed (one time-based per-seller split, 60 training /
27 test lagged transitions), the random forest reaches accuracy 0.815 and
AUC 0.821, versus a persistence baseline (predict today's own label as
tomorrow's) at accuracy 0.815 and AUC 0.685. A logistic regression on the
same four raw indicators reaches accuracy 0.852 and AUC 0.870 — the
strongest single-seed result of any candidate tested. Equal-weight and
learned-weight combination scores reach only 0.185 and 0.259 accuracy
respectively, despite an AUC (0.859 for both) comparable to the
classifiers'; `RESULTS_PHASE_A_B.md` attributes this to those scores being
well-ranked but miscalibrated against a 0.5 decision cutoff, not to a lack
of signal. Across a 5-seed robustness check (accuracy only), the
persistence baseline averages $0.867 \pm 0.030$, the random forest
$0.852 \pm 0.041$, and logistic regression $0.815 \pm 0.107$.

**This result must be stated with its exact shape, not simplified**: the
random forest's AUC clearly exceeds persistence's on the single-seed table
(0.821 vs. 0.685), but its raw *accuracy* is tied with persistence on that
same table and slightly *behind* it on the 5-seed robustness check. "The
predictive gate outperforms persistence" is therefore an AUC-led finding,
not an unqualified accuracy win. A real-data check (`n=12` lagged
transitions, 8 train / 4 test) is reported in the source document as
**not informative** — every candidate predicts "not good" for all four
test points, so the resulting 75% accuracy is an artifact of the small
sample, not a finding, and is excluded from any performance claim here.

**Evidence gap, stated rather than filled**: a separate benchmark
(`experiments/stage2_gate_benchmark_experiment.py`) evaluates the frozen,
calibrated gate against persistence on a different, larger held-out
population (the bus-seeded evaluation trajectories, not Phase A's per-seed
split). Figures for this benchmark exist only in prior, unsaved console
output — no `results/*.json` or `*.md` file documents them — and per this
report's constraints the script was not rerun to regenerate them. **No
number from that benchmark is cited anywhere in this report.**

### 4.1.1 Stage 2 held-out benchmark: results, and why it is not comparable to the above [OBSERVED]

*Source of record: `results/stage2_gate_benchmark.json`, produced by
running `experiments/stage2_gate_benchmark_experiment.py` after the
evidence gap above was first identified. Phase A figures re-cited below
are unchanged from `RESULTS_PHASE_A_B.md:39-45,67-73`; neither table was
rerun for this addendum.*

The evidence gap noted immediately above has since been closed: on a
held-out population of 232 lagged day-transitions — generated from 8
bus-specific seeds (`bus_seed = 50000 + bus_index`, buses
{3,4,5,6,8,9,10,11}) across the same three archetype families used
throughout this report — the frozen, calibrated RF gate (threshold
0.528117, selected by Youden's J on a disjoint calibration-seed fold)
reaches accuracy 0.8879 and AUC 0.9292, against a persistence baseline of
accuracy 0.8793 and AUC 0.8648 on the identical held-out rows.

**This result must not be read as confirming, extending, or contradicting
the single-seed and 5-seed figures above — it is a different evaluation
under a different protocol, not a repetition of the same one:**

- **Model-fitting and threshold.** The single-seed and 5-seed figures above
  each come from a *freshly refit* RF/logistic-regression, scored at a
  hardcoded 0.5 cutoff, with no separate calibration step
  (`src/reliability_prediction.py`'s `evaluate_candidates`). The Stage 2
  benchmark instead fits **one** RF once, on pooled calibration-seed data
  (seeds 101-105), with its decision threshold selected separately via
  Youden's J on a disjoint calibration fold, then frozen before the
  evaluation seeds are ever touched.
- **What "held out" means.** The single-seed/5-seed test folds are the
  *later days of the same generated trajectory* their training fold came
  from (a within-trajectory chronological holdout,
  `experiments/reliability_prediction_experiment.py:55-58`). The Stage 2
  benchmark's evaluation rows instead come from seeds never used in
  fitting or threshold selection at all (bus-seeds 50003-50011 vs.
  calibration seeds 101-105,
  `experiments/stage2_gate_benchmark_experiment.py:56-58`) — a cross-seed
  holdout, not a within-trajectory one.
- **Archetype coupling, stated without overstating it.** In both the
  single-seed and 5-seed tables, every seed's three archetypes
  (`reliable`/`flaky`/`strategic_canceller`) are generated by
  `archetype_trades(archetype, n_days, seed=seed)` with the *same* seed
  value passed to all three in one run
  (`experiments/reliability_prediction_experiment.py:55-58,66-70`); because
  `archetype_trades` seeds a fresh `np.random.default_rng(seed)` per call
  (`src/trade_simulator.py:153`), the three archetypes under one seed draw
  from the identical underlying random stream, filtered through different
  per-archetype thresholds. Different seed *values* (0 vs. 1 vs. ... vs.
  101) still produce independent streams from each other — this coupling
  is only *within* one seed, across its three archetypes, not *across*
  seeds, and it does not make any of the reported results invalid. It does
  mean the 5-seed check is 5 independent draws of a coupled triple, not 15
  independent sellers. The Stage 2 evaluation population avoids this
  specific coupling: each of its 8 buses has both its own distinct seed
  and exactly one archetype.

**The two protocols' accuracy findings point in different directions, and
that is expected, not a contradiction to resolve**: the 5-seed check found
persistence narrowly *ahead* of the random forest on mean accuracy (0.867
vs. 0.852), while the Stage 2 benchmark finds the random forest narrowly
*ahead* of persistence on accuracy (0.8879 vs. 0.8793) and more clearly
ahead on AUC (0.9292 vs. 0.8648). These figures must not be pooled,
averaged, or cited together as either confirming or overturning one
another — they describe different artifacts (a repeatedly-refit,
uncalibrated small model vs. one frozen, calibrated model) evaluated under
different holdout designs.

**What the Stage 2 benchmark does and does not support.** It is genuine
[OBSERVED] evidence that the frozen, calibrated gate outperforms
persistence — more clearly on AUC than on accuracy — on a held-out draw of
*new random seeds within the same three archetype families* already used
throughout this report. It does **not** establish generalization to new
behavior types or real-world sellers, and it is a single evaluation draw:
no repeated-seed sweep of this frozen model exists, so consistent
outperformance across evaluation seeds is not established either way. The
232 held-out pairs are not 232 independent scenario draws — they reduce to
8 independent bus-seed draws from 3 underlying archetype families (3
reliable, 3 flaky, 2 strategic_canceller), the same kind of scope limit
already stated for the 377-slot population in Section 6. No confidence
interval or significance test has been computed for this comparison, and
none should be inferred from the numbers above.

As with every other result in this section, this finding concerns only the
predictive reliability gate (`src/reliability_gate.py`) evaluated on this
project's synthetic archetype population. It says nothing about, and must
not be read as improving, the bounded reputation-score formulation
(`reputation_v2.py`) or the descriptive trade-reliability construct
(`trade_reliability.py`) — see "Evidence classification" above — and it
provides no basis for a claim that this project's complete model
outperforms the base paper, which contains no predictive-gate counterpart
to compare against.

### 4.2 Fulfillment and unmet demand [VERIFIED invariants / OBSERVED magnitudes]

The accounting identity `requested = credited + unmet` holds by
construction (enforced at `SettlementRecord` construction, Stage 1) and was
re-verified across all 689 Stage 4F decision blocks with zero violations
(Section 6). The fulfillment-rate convention used throughout is a
ratio-of-sums, not a mean-of-ratios:

$$\text{fulfillment\_rate} = \frac{\sum \text{credited\_kWh}}{\sum \text{requested\_kWh}}$$

At 100% subscription and the frozen threshold, `results/stage4c_primary_comparison.json`
reports, for both snapshots, MSB and Policy 0 fulfillment of 1.0 (nothing
is ever curtailed under either), falling to **0.3985** (max-energy
snapshot, 9.3307 kWh unmet) and **0.4653** (min-nonzero-energy snapshot,
4.4187 kWh unmet) under Policy 2/Policy 3 — identically, since Policy 3 is
proven and verified a no-op here (`policy3_reassignment_is_noop_at_100pct:
true`, both snapshots; 0.0 kWh reassigned).

### 4.3 Subscription sensitivity [OBSERVED]

At 50% subscription (`results/stage4d_subscription_sensitivity.json`),
Policy 3's reassignment becomes active: fulfillment rises from Policy 2's
**0.3985 → 0.7970** (max-energy snapshot; 6 reassignment records, 3.0909
kWh reassigned) and **0.4653 → 0.9305** (min-nonzero snapshot; 4 records,
1.9224 kWh reassigned). The H3 cross-stage invariant — Policy 2's physical
grid metrics at 50% subscription must be bit-identical to the 100%-
subscription case, since physical dispatch depends only on
offer/accept-reject, never on subscription fraction — holds **exactly**
(zero mismatches, both snapshots), confirming the design is
subscription-invariant by construction, not by coincidence.

### 4.4 Threshold sensitivity [OBSERVED]

On the two Stage 4a snapshots (`results/stage4e_threshold_sweep.json`),
every one of the five swept thresholds $\{0.3, \ldots, 0.7\}$ produces an
*identical* accept/reject decision: scores cleanly separate into an
accepted cluster (buses 3, 6, 10 — the `reliable` archetype — scoring
0.75-0.82) and a rejected cluster (the remaining five buses scoring
0.001-0.07), with nothing falling inside $[0.3, 0.7)$. Reported honestly at
the time as "redundant confirmation across five values, not five
independent pieces of evidence."

Scanning the full 377-slot population (`results/stage4f_population_scan.json`)
overturns that impression at scale: **247 of 377 slots (65.5%) are
threshold-discriminating** by the definition $D(0.3) \neq D(0.7)$, where
$D(t) = \{\text{bus} : \text{score}(\text{bus}) \geq t\}$. Independently
confirmed, however: the gate's score for a given bus is mathematically
constant across all 13 hours of a day (it depends only on the prior day's
aggregated window), so **247 discriminating slots are exactly 19
discriminating days out of 29, repeated 13× each — not 247 independent
observations.** Grouping the five swept thresholds by their resulting
decision set gives 130 slots with one group (no threshold effect at all),
182 with two, and 65 with three; of the 247 multi-group slots, 239
produce a numerically distinct Policy 2 physical outcome from the
headline (frozen-threshold) group, and 8 do not (the alternate group's
entire physical dictionary is bit-identical to the headline's — a
genuine, verified finding, not a partial match on one field).

A concrete example (day 1, hour 6): the frozen threshold accepts buses
{3, 6, 10}; threshold 0.7 instead accepts only {3, 10}. Fulfillment falls
from 0.440 to 0.284, and the Policy 2 physical outcome shifts measurably
($v_{\min}$: 0.9442317 → 0.9442072; $J_V$: $1.3999\times10^{-4} \to
1.4163\times10^{-4}$; losses: 0.17762 → 0.17776 MW).

### 4.5 Grid impacts [OBSERVED]

Across all 377 headline (frozen-threshold) slots, the Policy 2-minus-MSB
delta was computed for seven grid metrics and found consistently
one-signed, with **zero sign flips in any of the seven**:

| Metric | n_negative | n_positive | n_zero | mean |
|---|---|---|---|---|
| `vm_pu_min` | 377 | 0 | 0 | $-9.00\times10^{-5}$ |
| `vm_pu_max` | 0 | 0 | 377 | $0.0$ |
| `vm_pu_mean` | 377 | 0 | 0 | $-5.41\times10^{-5}$ |
| `voltage_violation_magnitude_jv` | 0 | 377 | 0 | $+5.31\times10^{-6}$ |
| `total_losses_mw` | 0 | 377 | 0 | $+4.52\times10^{-4}$ |
| `line_loading_pct_max` | 0 | 377 | 0 | $+0.135$ |
| `trafo_loading_pct_max` | 0 | 377 | 0 | $+0.0293$ |

*(`results/stage4f_population_scan.json`, §`summary.policy2_minus_msb_delta_summary`,
independently re-derived from the stored headline physical dictionaries
during the Stage 4F audit — not merely read from a precomputed summary
field.)* Notably, `vm_pu_max` is **bit-identical** between Policy 2 and
MSB on every one of the 377 slots — the feeder's maximum-voltage bus is
evidently unaffected by curtailing these specific PV buses.

**This sign-consistency claim must always carry its exact boundaries**: it
covers exactly these **seven reported metrics**, over exactly these
**377 evaluated headline slots**, on **this one CIGRE MV benchmark
feeder**, under **this report's documented dispatch and generation
assumptions** (household-scale `nominal_kWh = 2.0` synthetic offers;
injection as a pure function of offered energy and accept/reject per
Section 2.6; the assumed 0.95-1.05 p.u. band). It is not a claim about any
other metric, slot count, feeder, or generation-scale assumption, and it
is not evidence that curtailment generally improves or worsens grid
conditions — only that, on this specific small-DER-relative-to-load
feeder, removing a small favorable injection nudges voltage and loss
metrics in the direction one would expect from removing *any* small
distributed generation source.

### 4.6 Synthesis

The predictive gate (4.1) produces a score that feeds the gating decision
(4.2's invariant chain), whose threshold sensitivity (4.4) and
subscription sensitivity (4.3) jointly determine how much curtailment this
modeled pipeline applies, which in turn sets the magnitude of the
grid-metric comparison in 4.5. This is a **controlled, within-model
comparison across policies on a fixed modeled mechanism** — MSB vs.
Policy 2, holding the gate, threshold, feeder, and offers fixed and
varying only the policy — not an observed causal chain in any real-world
sense, and not evidence that this mechanism would behave the same way
outside this synthetic pipeline. The clearest single narrative thread
running through Sections 4.1-4.5 is the escalation from a 2-snapshot
threshold-insensitivity finding (4.4, Stage 4e) to a population-scale
result showing the same threshold choice *does* matter on 19 of 29 days —
the central methodological lesson of this project is that a robustness
conclusion drawn from a handful of snapshots can be reversed by scanning
the full population, even when nothing about the underlying model changes.

---

## 5. Claim-to-Evidence Matrix

| # | Claim | Classification | Source artifact / test | Metric / denominator | Limitation |
|---|---|---|---|---|---|
| 1 | Allocation/settlement ledger identities hold under all tested and audited conditions | [VERIFIED] | `tests/test_stage1_allocation.py` (85 checks); Stage 4F audit (689 decision blocks) | Exact dataclass/field equality; `FLOAT_TOLERANCE=1e-9` where floats are compared | 3 of 4 Stage 4F invariants verifiable only as a stored boolean tally, not independently reconstructed (Section 6) |
| 2 | Policy 2 ≡ Policy 3 at 100% subscription | [VERIFIED] + [OBSERVED] | Algebraic proof (`P2P_ALLOCATION_MODEL_SPEC.md` Rev. 4 §5); `tests/test_stage3_reassignment.py` (95); `results/stage4c_primary_comparison.json` | Exact ledger equality; 0.0 kWh reassigned, both snapshots | Holds only at `subscription_fraction=1.0` by construction, not a general reassignment claim |
| 3 | The predictive gate's AUC clearly exceeds persistence on synthetic single-seed data; raw accuracy is tied or slightly behind persistence depending on table | [OBSERVED] | `RESULTS_PHASE_A_B.md` | Accuracy & AUC; single-seed n_test=27; 5-seed robustness (accuracy only) | Real-data check (n=12) is non-informative per the source document itself; a separately-cited "n=232" figure is unverified from any saved file and excluded here |
| 4 | Reassignment raises fulfillment at 50% subscription (0.3985→0.7970 and 0.4653→0.9305) | [OBSERVED] | `results/stage4d_subscription_sensitivity.json` | Fulfillment rate (ratio-of-sums), both snapshots | Only 2 snapshots tested at 50% subscription, unlike the full-population threshold test |
| 5 | 2 hand-selected snapshots show 0 threshold-sensitive scores | [OBSERVED] | `results/stage4e_threshold_sweep.json` | $D(0.3) \neq D(0.7)$ per snapshot | Superseded in scope by claim 6; retained to show why population-scale testing was necessary |
| 6 | The full population shows 19/29 distinct days are threshold-discriminating (247/377 slots, with the hour dimension contributing no new scoring information) | [OBSERVED] | `results/stage4f_population_scan.json` | Day-level, not slot-level, denominator | Only 8 bus-seeded processes / 3 archetypes underlie the 29 days |
| 7 | Curtailment's effect is small and sign-consistent on 7 reported grid metrics, across 377 evaluated slots, on this feeder, under this report's dispatch/generation assumptions | [OBSERVED] | `results/stage4f_population_scan.json` | Sign/magnitude distribution per metric, n=377 each | Strictly scoped to the 7 listed metrics/377 slots/this feeder/these assumptions; not generalizable to other metrics, feeders, or DER penetration levels |
| 8 | No real-world predictive or grid-benefit claim is made | [NOT VALIDATED] (a claim boundary, not a finding) | — | — | Stated explicitly to prevent rows 1-7 from being over-read |

---

## 6. Limitations and Validity Threats

- **Synthetic data only.** Phase A's limited real-data component (n=12,
  non-informative per its own documentation) is kept separate from this
  synthetic grid-impact work throughout — never pooled.
- **Only 8 independently-seeded bus processes, themselves only 3
  underlying archetypes.** Both denominators are stated wherever a
  population-level number appears in this report.
- **377 time slots collapse to 29 distinct day-level score vectors.** The
  gate's score depends only on the prior day's aggregate, constant across
  a day's 13 hours; the hour dimension adds no new *scoring* information
  (though it does add new *generation-magnitude* information — the
  grid-delta statistics in Section 4.5 remain genuinely 377-valued).
  Statistical independence *across* the 29 days is not established: a
  lag-1 autocorrelation diagnostic on each bus's day-level accuracy
  feature (n=29, no multiple-comparison correction across the 8 buses
  tested) found one borderline-significant bus (bus 4: $r=0.382$,
  $t=2.15$, $df=27$) and one approaching significance (bus 9: $r=0.343$,
  $t=1.90$); neither result is treated as proof of either independence or
  dependence, and no i.i.d. confidence interval is computed anywhere on
  these day-level statistics.
- **Household-scale synthetic offers evaluated on a feeder-scale
  network.** `nominal_kWh = 2.0` per trade vs. a 44.74 MW total feeder
  load; curtailment removes a small fraction of an already-small
  injection (1.71 MW total DER in the unmodified benchmark). Findings
  should not be read as applying to utility-scale DER penetration.
- **The 0.95-1.05 p.u. voltage band is an assumed study criterion**, not a
  value provided by the CIGRE benchmark object or verified against a
  specific published CIGRE limit.
- **Three Stage 4F invariants are verifiable only as stored boolean
  results.** Policy 0/Policy 2 decision equality, Policy 2/Policy 3 ledger
  equality, and MSB/Policy 0 injection equality were confirmed `True` for
  all 689 decision blocks (377 headline + 312 non-headline swept groups)
  computed during the Stage 4F run, but the underlying raw decisions,
  ledger records, and injection values were not persisted to the saved
  JSON — only `grid_metrics_policy2_equal_policy3` could be independently
  re-derived from stored data during the audit (0 mismatches across all
  689 blocks). This is a format limitation of the saved artifact, not a
  defect found in the implementation.
- **The predictive gate and the learned-weight scoring objective are
  distinct mechanisms** (see "Evidence classification"); this report's
  findings concern only the former.
- **No claim anywhere in this report that settlement accounting
  establishes actual seller-to-buyer electrical delivery.**

---

## 7. Discussion and Conclusions

### 7.0 Framing

Passing a test suite or a read-only audit establishes that the
*implementation behaves as designed* — it does not establish that the
design is empirically correct, predictively useful, or applicable outside
this synthetic population. The three subsections below are kept separate
for exactly this reason.

### 7.1 Tested implementation properties [VERIFIED]

The pipeline's internal correctness is established: deterministic
reproducibility of every stage; the ledger/physical separation enforced
structurally, not by convention; the four core invariants holding across
689 decision blocks (with the stored-boolean-only caveat on three of
them); 568 passing checks across 8 suites, including mutation-style
negative controls demonstrating those checks are not vacuous. This is a
statement about the code, not about the world.

### 7.2 Observed experimental results [OBSERVED]

Strictly scoped to this synthetic population and this feeder: the
predictive gate's AUC-led (not accuracy-led) advantage over persistence
(4.1); threshold sensitivity invisible at 2-snapshot scale and visible at
29-day scale (4.4); a 7-metric, 377-slot, sign-consistent grid effect on
this one feeder (4.5). These are facts about what this particular
experiment produced, not claims about any other system producing the same
result.

### 7.3 Unvalidated real-world claims [NOT VALIDATED]

Real-world predictive validity of trade-reliability signals;
generalization beyond this feeder/archetype population; any claim that
this mechanism would behave the same way against real prosumer behavior
or a different distribution network. No result in 7.1 or 7.2, however
well-tested or clearly observed, is evidence for anything in this
paragraph.

### 7.4 What would be required before a real-world claim

Real seller-behavior data at sufficient volume and diversity to assess the
gate's predictive validity outside synthetic archetypes; a feeder/DER model
matched to an actual deployment context (not household-scale offers on a
CIGRE benchmark); a larger set of genuinely independent generating
processes, not merely more time slots drawn from 8 seeds; and a defined
dispute/settlement mechanism beyond this project's ledger model.

### 7.5 Suggested future work (options, not commitments)

A combined threshold×subscription sweep across the full 377-slot
population; additional independent-seed replicates (would require
extending the frozen §6(b) generation rule in `P2P_ALLOCATION_MODEL_SPEC.md`
— a new design decision needing separate approval, not assumed here); a
second benchmark feeder to test whether the grid-impact direction found in
Section 4.5 is a property of this specific feeder or something more
general.

---

## 8. References

- Yapa, C., de Alwis, C., Wijewardhana, U., Liyanage, M., Ekanayake, J.,
  "Empowering P2P Energy Networks: A Blockchain-Based Multi-Parameter
  Reputation Management System for Grid Enhancement," *IEEE Open Access
  Journal of Power and Energy*, vol. 12, pp. 614-624, 2025. DOI:
  10.1109/OAJPE.2025.3603938. **Verified** against the CrossRef DOI
  metadata record for this exact DOI (authoritative publisher-submitted
  record; author order, title, journal, volume, and page range all match
  this repository's prior citation text, with the DOI and page range now
  added). The CrossRef record also confirms the journal's ISSN
  (2687-7910, electronic) is *IEEE Open Access Journal of Power and
  Energy*, not *IEEE Power and Energy Technology Systems Journal*
  (ISSN 2332-7707) — a mismatch found in one secondary repository record
  (a university research-portal page) during verification and not
  adopted. **Unresolved**: this check verified the bibliographic record
  only (authors, title, venue, volume, pages, DOI) via CrossRef; the
  paper's substantive content was not re-read or checked against Phase
  1's implementation in this pass, and remains out of scope per §1.5.
- Task Force C6.04 (Study Committee C6), "Benchmark Systems for Network
  Integration of Renewable and Distributed Energy Resources," CIGRE
  Technical Brochure 575, 2014, 119 pp. **Verified** directly on the
  publisher's page (e-cigre.org, publication detail 575) and
  cross-confirmed via pandapower's own official documentation, which
  names this exact Technical Brochure as the source of
  `create_cigre_network_mv` (the function this project uses). No DOI is
  issued for CIGRE technical brochures; Reference 575 is CIGRE's own
  identifier for this document. A related, differently-parameterized 2006
  IEEE PES paper (Rudion, Orths, Styczynski, Strunz, "Design of benchmark
  of medium voltage distribution network for investigation of DG
  integration") is cited by pandapower's documentation as a correlated
  source, not the one this project's network is built from.
- Thurner, L., Scheidler, A., Schäfer, F., Menke, J., Dollichon, J.,
  Meier, F., Meinecke, S., Braun, M., "pandapower—An Open-Source Python
  Tool for Convenient Modeling, Analysis, and Optimization of Electric
  Power Systems," *IEEE Transactions on Power Systems*, vol. 33, no. 6,
  pp. 6510-6521, Nov. 2018. DOI: 10.1109/TPWRS.2018.2829021. **Verified**
  against pandapower's own official "Citing pandapower" documentation
  page (the tool's self-declared citation request) and corroborated by an
  independent institutional publication record (Universität Kassel). This
  reference correctly supports the report's claim: `grid_feeder_baseline.json`
  itself records `"pandapower_version": "2.14.10"` as the AC power-flow
  engine this project actually used.
- Pedregosa, F. et al., "Scikit-learn: Machine Learning in Python,"
  *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825-2830,
  2011. **Verified** directly against JMLR's own official paper page and
  BibTeX record (jmlr.org). This reference correctly supports the
  report's claim: `src/reliability_gate.py` imports `RandomForestClassifier`
  and `roc_curve` from `sklearn.ensemble`/`sklearn.metrics`, matching the
  predictive gate described in Section 2.3.
- The 13-bus distribution-network prosumer dataset underlying the base
  paper's own validation, referenced in this repository's `README.md`
  ("Datasets used" section). **Out of scope per Section 1.5** — listed
  here for completeness only; not independently verified and not
  elaborated further, since Phase 1's own data/results are not this
  report's subject.
- No other citation is asserted. Any reference judged necessary during a
  future revision will be flagged here, not invented.
- **Verification status (updated)**: all four references above have now
  been checked against a primary or publisher source (CrossRef's DOI
  metadata record for Yapa et al.; e-cigre.org's own publication page for
  the CIGRE Technical Brochure; pandapower's own citation page for
  Thurner et al.; JMLR's own paper page for Pedregosa et al.) — not
  merely reproduced from this repository's own prior text. The one
  remaining, explicitly unresolved item is noted inline above: Yapa et
  al.'s bibliographic record is verified, but its substantive content was
  not re-read or checked against Phase 1's implementation, which is out
  of scope for this report regardless (§1.5). The 13-bus prosumer-dataset
  citation below remains unverified and out of scope, as before.

---

## Appendix A: Stage-by-Stage Experiment History

| Stage | Research question / purpose | Method | Test file (checks) | Results artifact |
|---|---|---|---|---|
| Phase A | RQ-A: predictive validity of trade-reliability indicators | Candidate comparison (equal-weight, learned-weight, persistence, logistic regression, random forest) on single-seed and 5-seed synthetic data, and on limited real data | — (prose report) | `RESULTS_PHASE_A_B.md` |
| Stage 1 | Allocation primitives; MSB baseline; BVB sanity check | `SellerOffer`/`BuyerRequest`/`SettlementRecord`; `allocate_seller_capacity`; `no_gating_baseline_policy` | `tests/test_stage1_allocation.py` (85) | `results/grid_feeder_baseline.json` |
| Stage 2 | RQ-A operationalized as a gate; calibration | RandomForest fit on `CALIBRATION_SEEDS=(101-105)`; Youden's J threshold selection; persistence-baseline benchmark | `tests/test_stage2_gating.py` (51) | (benchmark figures not persisted — Section 4.1 gap) |
| Stage 3 | Policy 3 (reassignment); the 100%-subscription no-op proof | `policy_3_reassignment`; `policy_3_fulfillment_rate` | `tests/test_stage3_reassignment.py` (95) | — |
| Stage 4 planning | Why curtailment must be sgen-side, not load-side; WKA7 exclusion | Empirical `pp.runpp` investigation of fixed-PQ load behavior | — | `REVIEW_PHASE_A_B_METHODOLOGY.md` |
| Stage 4a | Snapshot selection methodology | Max/min-nonzero aggregate-energy slot selection over the 377-slot population | `tests/test_stage4a_snapshot_selection.py` (42) | `results/stage4a_snapshot_selection.json` |
| Stage 4b | Physical dispatch mechanics; $J_V$/loss metric additions | `src/grid_dispatch.py`; additive `run_power_flow` extensions | `tests/test_stage4b_grid_dispatch.py` (74) | `results/grid_feeder_baseline_PRE_STAGE4B.json` (preserved pre-change reference) |
| Stage 4c | RQ-B primary comparison, 100% subscription, 2 snapshots | MSB/Policy0/Policy2/Policy3 at the frozen threshold | — (covered by 4b/4d/4e suites) | `results/stage4c_primary_comparison.json`, `results/stage4c_primary_comparison_PRE_AUDIT.json` |
| Stage 4d | Subscription sensitivity, 50% vs. 100% | Same 4 policies at `subscription_fraction=0.5`; H3 cross-stage check | `tests/test_stage4d_subscription_sensitivity.py` (109) | `results/stage4d_subscription_sensitivity.json` |
| Stage 4e | Threshold sweep $\{0.3..0.7\}$, 2 snapshots | Decision-transition analysis across the swept grid | `tests/test_stage4e_threshold_sweep.py` (142) | `results/stage4e_threshold_sweep.json` |
| Stage 4f | Full-population robustness scan, 377 slots | Decision-set deduplication; invariant-enforced-by-hard-stop design; temporal-dependence diagnostics | `tests/test_stage4f_population_scan.py` (50) | `results/stage4f_population_scan.json` |

**Total: 568 checks across 8 test files.** This count and "all passing" are
**reported results from this project's working history** (most recently,
a fresh run performed during the Stage 4F audit, prior to this document
being drafted) — no test suite was rerun as part of writing or reviewing
this report itself. Appendix D lists the exact commands to reproduce this
count independently.

Each stage's detailed "approved decisions" and "stop for review" gates
(documented across this project's working history, e.g.
`P2P_ALLOCATION_MODEL_SPEC.md` Revisions 1-4) are summarized here as the
project's quality-control process; they are not re-litigated in this
report.

---

## Appendix B: Metric Definitions

- **Voltage violation magnitude**:
  $J_V = \sum_{\text{bus}} \big[\max(0.95-v,0)^2 + \max(v-1.05,0)^2\big]$ —
  a continuous penalty, not a simple violation count, so that a near-miss
  and a severe excursion are distinguishable.
- **Fulfillment rate** (ratio-of-sums, not mean-of-ratios):
  $\dfrac{\sum \text{credited\_kWh}}{\sum \text{requested\_kWh}}$.
- **Youden's J**: $J = \text{TPR} - \text{FPR}$, maximized over candidate
  thresholds from `sklearn.roc_curve` (the `inf` sentinel threshold
  filtered out before the max); ties within `1e-9` broken toward the
  highest threshold.
- **Discriminating slot**: a `(day, hour)` slot for which
  $D(0.3) \neq D(0.7)$, where $D(t) = \{\text{bus} : \text{score} \geq t\}$
  — i.e., at least one bus's score lies in $[0.3, 0.7)$.
- **`bus_seed`**: $50000 + \text{bus\_index}$ (e.g., bus 3 → seed 50003).
- **Energy-to-power conversion**: $P_{\text{MW}} = E_{\text{kWh}} /
  (\text{hours} \times 1000)$, assuming constant power over the interval.

---

## Appendix C: Acceptance-Test Inventory

| Test file | Checks | Notable negative controls |
|---|---|---|
| `tests/test_stage1_allocation.py` | 85 | NaN/Infinity/negative/non-numeric rejection; duplicate-request-key rejection |
| `tests/test_stage2_gating.py` | 51 | Malformed feature-input handling; reversed-class-order mock model for `positive_class_column` |
| `tests/test_stage3_reassignment.py` | 95 | Invalid `subscription_fraction` rejection across all 5 entry points |
| `tests/test_stage4a_snapshot_selection.py` | 42 | Day-0 exclusion enforcement; empty/all-zero input rejection |
| `tests/test_stage4b_grid_dispatch.py` | 74 | Capacity-exceeded rejection (never clamps); aggregate sgen accounting invariant |
| `tests/test_stage4d_subscription_sensitivity.py` | 109 | H3 loud-failure modes (missing snapshot key, mismatched day/hour, deliberately perturbed field) |
| `tests/test_stage4e_threshold_sweep.py` | 142 | Cross-stage MSB regression vs. Stage 4C; controlled all-accept branch exercise for `policy2_equals_msb_grid`; monkeypatched transition exercise |
| `tests/test_stage4f_population_scan.py` | 50 | Mutation-style invariant-violation control (deliberately mismatched `GatingDecision`); mutation-style known-snapshot tampering control |
| **Total** | **568** | |

---

## Appendix D: Reproducibility Details

- Frozen calibrated threshold: **0.528117** (exact: 0.5281167233807601).
- Evaluation bus-seeds: $\text{bus\_seed} = 50000 + \text{bus\_index} \in
  \{50003, 50004, 50005, 50006, 50008, 50009, 50010, 50011\}$.
- Calibration seeds: $\{101, 102, 103, 104, 105\}$ — confirmed disjoint
  from the evaluation bus-seeds by direct enumeration.
- Reproduction commands (run from the project root). Six of these
  regenerate results that already exist as saved artifacts cited
  throughout this report; running them should reproduce those files
  exactly, given the fixed seeds in this appendix:
  ```
  python experiments/reliability_prediction_experiment.py
  python experiments/stage4a_snapshot_selection_experiment.py
  python experiments/stage4c_primary_comparison_experiment.py
  python experiments/stage4d_subscription_sensitivity_experiment.py
  python experiments/stage4e_threshold_sweep_experiment.py
  python experiments/stage4f_population_scan_experiment.py
  ```
  The seventh regenerates a benchmark whose output is **not** currently
  persisted anywhere (Section 4.1's evidence gap) — it does not reproduce
  an existing saved artifact, only **produces one for the first time**:
  ```
  python experiments/stage2_gate_benchmark_experiment.py   # NOT YET PERSISTED -- regenerates the missing Section 4.1 benchmark, does not reproduce a saved file
  ```
- Test commands:
  ```
  python -I tests/test_stage1_allocation.py
  python -I tests/test_stage2_gating.py
  python -I tests/test_stage3_reassignment.py
  python -I tests/test_stage4a_snapshot_selection.py
  python -I tests/test_stage4b_grid_dispatch.py
  python -I tests/test_stage4d_subscription_sensitivity.py
  python -I tests/test_stage4e_threshold_sweep.py
  python -I tests/test_stage4f_population_scan.py
  ```

---

## Appendix E: Glossary

- **BVB** — Benchmark-Validation Baseline; the unmodified CIGRE MV network.
- **MSB** — Matched-Snapshot Baseline; no-gating physical reference.
- **Policy 0 / 2 / 3** — see Section 2.5's definitions table.
- **$J_V$** — continuous voltage-violation-magnitude metric (Appendix B).
- **Discriminating slot** — see Appendix B.
- **Bus-seed vs. calibration-seed** — disjoint seed families for the
  evaluation population and the gate-calibration population respectively
  (Section 2.3, Appendix D).
- **Phase 1** — this repository's separate, prior reputation-management
  re-implementation (Section 1.5); not this report's subject.
