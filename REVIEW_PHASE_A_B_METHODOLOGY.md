# Methodology Review: Phase A / Phase B

A critical audit of `src/reliability_prediction.py`,
`experiments/reliability_prediction_experiment.py`, `src/grid_simulation.py`,
`experiments/grid_feeder_validation_experiment.py`, and the design docs that
proposed them. **No reputation formula or trading policy was implemented or
changed in this review** — only read-only inspection and small, disposable
verification scripts (not saved to the repo) run to check specific claims.

## Headline finding

Phase A's code is sound (verified empirically, see §1). **Phase B's
proposed generation-scaling model is not sound** — it was verified
empirically (see §2A) that it cannot represent unmet P2P demand at all,
which is the central quantity the whole grid-impact claim depends on. This
is a real flaw in what I proposed last turn, not a hypothetical one. §3
proposes a corrected minimum model before any trading code is written.

---

## 1. Phase A code audit

### 1.1 Leakage check — verified empirically, not just by reading

Ran a direct check (temporary script, not saved) printing each synthetic
seller's train/test day ranges after `time_based_split`:

```
flaky:                train days 0-19 (n=20) | test days 20-28 (n=9) | overlap: False
reliable:             train days 0-19 (n=20) | test days 20-28 (n=9) | overlap: False
strategic_canceller:  train days 0-19 (n=20) | test days 20-28 (n=9) | overlap: False
```

No overlap, train strictly precedes test, for every seller. The chronological
split works as documented. `build_lagged_pairs` also confirmed correct: it
pairs day *d*'s features with day *d+1*'s label and skips (rather than
bridges) any day-index gap, so no transition is invented across a missing
day.

### 1.2 Does every predictive feature exist strictly before the outcome?

Yes. `build_lagged_pairs` takes `row[FEATURE_COLS] = day d's own indicators`
and `next_label = day d+1's label` — the label being predicted is always
one day ahead of the features used to predict it. The "today's own label"
field is kept separately (`row["label"]`) purely to drive the persistence
baseline, and is itself from day *d* (not day *d+1*), so it isn't leaking
the target either.

### 1.3 Does weight learning leak test-period information?

No, verified by reading `evaluate_candidates`: `optimize_trade_weights` is
called only on `train_component_records`, built exclusively from `train`
rows. Test rows never enter the weight-fitting call.

**However, a real methodological limitation, not a leakage bug**: that same
call fits weights against `trade_harm_index` (from `weight_optimizer.py`),
which is built from the *same window's own* accuracy/timeliness/cancellation/
dispute columns — **not** from `next_label` at all. So "learned-weight
score" in this experiment is not actually a model fit to predict the
next-day outcome; it's the project's pre-existing weight-learning procedure,
reused out of its original context, which happens to get evaluated against
a next-day label it was never trained toward. This explains why its
accuracy (0.259) tracks the equal-weight score (0.185) much more closely
than it tracks logistic regression (0.852) — they're not really doing the
same kind of task. This should be stated explicitly wherever these results
are reported: **only logistic regression and random forest are genuine
"fit-to-predict-next-day" candidates; equal-weight and learned-weight scores
are "does the project's existing scoring rule happen to also rank future
outcomes well," a different and weaker claim.**

### 1.4 Do the baseline and every model use exactly the same test observations?

Yes, verified by reading `_score_candidate`: every candidate (`equal_weight`,
`learned_weight`, `persistence`, `logistic_regression`, `random_forest`)
reads `y_test` from the same `test["next_label"]` array, in the same row
order, for a given run. Directly comparable within a run.

### 1.5 Are the reported AUC/accuracy numbers correct?

Spot-checked `equal_weight_score`'s reported accuracy (0.185) against its
printed `predictions`/`actual` arrays by hand: 5 matches out of 27 test rows
= 0.185 — matches exactly. `roc_auc_score` usage is standard (continuous
score vs. binary label) and the `None`-on-single-class guard is correct
(AUC is undefined with one class present, and this is handled rather than
silently returning a misleading number — confirmed this fired correctly for
the real-data logistic/random-forest "skipped" entries).

### 1.6 The three-synthetic-identity problem — real, and not fully addressed

Each single-seed run pools 27 test transitions, but those come from only 3
underlying stochastic processes (one per archetype) — the within-seller
transitions are autocorrelated (an archetype's day 21 isn't an independent
draw from its day 20), so the *effective* sample size behind each single-run
accuracy/AUC number is much closer to 3 than 27. The 5-seed robustness table
(§ of `RESULTS_PHASE_A_B.md`) partially compensates by resampling the whole
generative process 5 times, but it reports only mean±std across seeds — it
does not correct the within-seed AUC/accuracy computation itself, which
still implicitly (and incorrectly) treats the 27 pooled rows as 27
independent samples when e.g. computing the ROC curve. **This isn't a coding
bug** — `roc_auc_score` is given what it's given — **it's a reporting
precision issue**: any confidence statement about these numbers should be
pinned to "3 independent seller trajectories, 5 reseeds" as the true
sample size, not "27 test points," and that caveat should travel with the
numbers everywhere they're cited (paper included).

### 1.7 What this experiment establishes vs. does not establish

**Establishes**: under the project's own synthetic archetype generator, the
trade-reliability score's raw ranking ability (AUC) is real and comparable
to a supervised baseline, but a naive 0.5 threshold miscalibrates it against
the label's true (~15-27%) prevalence. This is a genuine, reproducible
property of the scoring formula's design (`squash()`'s 0.5-centering),
independent of any particular dataset.

**Does not establish**: anything about real-world predictive validity. The
real-data run is not weak evidence for this — it is **no evidence**, because
`train_label_balance = 0.0` means the supervised candidates had nothing to
learn from, and the unsupervised candidates' 0.75 accuracy / 0.167 AUC on
4 test points is sampling noise, confirmed by the fact that AUC is worse
than chance. Stating "synthetic validation ≠ real-world validation" (already
done in `RESULTS_PHASE_A_B.md`) is correct and should stay exactly that
blunt in the paper.

### 1.8 Reproducible discrepancies found

None beyond the §1.3 framing issue above (not a code defect, a labeling
precision issue in how "learned-weight score" should be described). Re-ran
both experiment scripts during this review; numbers reproduced exactly.

---

## 2. Physical-meaning audit of the grid-impact proposal

The proposal under review (from `EXPERIMENT_DESIGN_GRID_IMPACT.md` and my
own elaboration in `RESULTS_PHASE_A_B.md`) was: scale a seller's `sgen`
active-power output by their trade-simulator delivered/promised ratio, run
power flow, read off voltage/loading metrics.

### A. When a seller fails, what physically happens?

**Verified empirically, not assumed.** Ran baseline CIGRE MV power flow,
then set `PV 8`'s `sgen.p_mw` to 0 (simulating a 100% trade failure) and
reran:

```
BASELINE:        ext_grid import = 43.1965 MW, total load served = 44.7421 MW
SELLER FAILS:     ext_grid import = 43.2283 MW, total load served = 44.7421 MW
Load served changed by:     0.0000 MW
ext_grid import changed by: +0.0318 MW  (≈ PV8's lost 0.03 MW + extra losses)
```

**Generation decreases. The buyer's load is NOT reduced by even one watt —
it is impossible for it to be, because pandapower loads are fixed-PQ and
always fully served by the slack bus.** The entire shortfall is silently
absorbed as extra import at `ext_grid`. There is no "transaction recorded
as failed" anywhere in this model — nothing short of changing the load
itself, or adding an explicit accounting layer outside the power-flow solve,
can represent a failed delivery as unmet demand.

**This means the generation-scaling proposal, as specified, cannot support
the claim it was built to test.** It can show "less local DER generation →
more upstream import → [some] voltage/loading change," which is a real and
measurable electrical effect, but it is not "unmet P2P demand," and must
not be labeled as such.

### B. Can the model identify which seller supplies which buyer?

No, and it structurally cannot without an added convention. AC power flow on
a meshed/radial network doesn't track "whose electron went where" — power is
fungible at each bus. Attributing delivered energy to a specific
buyer-seller pair requires an explicit allocation/bookkeeping convention
layered on top of (not derived from) the physical solve — e.g., treating the
matched trade quantities as a scheduling input that determines net bus
injections, and treating power flow purely as a feasibility check on that
aggregate pattern, never as a trace of individual contracts. This is
standard practice in the P2P-trading-with-grid-constraints literature and
should be adopted explicitly (see §3) rather than implied by the generation-
scaling shortcut.

### C/E. Does reassignment respect generator limits, capacity, feasibility?

The reassignment rule proposed last turn ("eligible if seller is below 80%
of rated `p_mw`") checks only the **generator's own** nameplate headroom. It
checks nothing about the network path between that generator and the
reassigned buyer, nothing about whether the resulting dispatch still
converges, and nothing about thermal/voltage limits along the way. It is a
capacity proxy, not a feasibility check. Calling a policy that uses only
this rule "grid-aware" would overstate what it does — genuine grid-awareness
requires rerunning power flow on the candidate reassignment and rejecting it
if it doesn't converge or pushes a metric past the stated (±5%, 100%
loading) limits, before accepting it as the scenario's outcome.

### D. Distinguishing unmet P2P demand from upstream supply

Directly answered by the §2A experiment: under the proposed model, there is
**no such distinction available** — every shortfall becomes upstream import,
always, by construction of a fixed-PQ-load power flow. Unmet demand must be
computed at a separate allocation-layer ledger (did the matching mechanism
find a seller for this request at all, before power flow even runs), never
inferred from a change in power-flow generation or import figures.

### F. Are the proposed metrics consistent and from the same scenarios?

Not as scoped last turn. Voltage/loading/loss metrics come from one model
(the physical PF solve); fulfillment/unmet-demand metrics were being
implicitly expected to also come from that same PF solve, which §2A shows is
impossible. They need to come from two different mechanisms — an allocation
ledger and a PF feasibility check — that both consume the *same* scenario
definition (same bus assignments, same time snapshot, same matched-trade
list) so that the two sets of metrics are at least describing the same
world, even though they're computed by different code paths. This two-layer
separation is the central correction in §3.

---

## 3. Minimum defensible model

### Essential components

1. **Two explicit layers, not one.**
   - **Allocation layer** (new, small, pure Python/pandas — no pandapower):
     given buyer requests and seller offers for one time snapshot, apply a
     trading policy (baseline / reliability-gated / reliability+grid-aware)
     to produce (a) a list of matched trades with quantities, (b) explicit
     unmet-demand bookkeeping for any buyer request that found no eligible
     seller, and (c) the resulting net injection/withdrawal **delta** at
     each affected bus relative to the CIGRE MV published baseline.
   - **Feasibility layer** (pandapower): apply that delta to the baseline
     network's `sgen`/`load` tables, run power flow, and report whether it
     converges and whether it stays within the stated limits. This layer
     never computes fulfillment — only grid legality.

2. **Snapshot-based, not a full time series.** The CIGRE MV network is a
   single static operating point, with no bundled load/generation profile
   across a day. Rather than inventing a 24-hour profile shape for a
   benchmark that doesn't ship one, use 2-3 **named, documented**
   representative snapshots (e.g. "midday high-PV / low-net-demand" and
   "evening peak demand / low-PV") with seller offer quantities drawn from
   the matching hour of the existing trade-simulator/real data. This is the
   smallest defensible way to get a time-varying result without fabricating
   a profile the benchmark doesn't provide.

3. **An explicit unit-conversion step, stated once.** Trade sizes here are
   household-scale (`archetype_trades`' default is 2.0 kWh over a 1-hour
   window ≈ 0.002 MW average); CIGRE MV's smallest PV bus is rated 0.03-0.04
   MW, i.e. roughly 5-20 archetype-sized households aggregated onto one bus
   — consistent with how the project's real 13-bus data already treats a
   "house complex" bus as dozens of pooled households (README's own
   documented modeling decision #2). Assigning one archetype's behavior to
   one PV bus should therefore be described explicitly as "this bus's
   aggregate behavior," not "this one seller," matching the project's
   existing, honest treatment of the same issue elsewhere.

4. **`WKA 7` (1.5 MW wind) must be excluded from the P2P seller pool.**
   Checked directly: it is 150x the capacity of the smallest PV bus and
   ~750x a single archetype trade size. It is a utility-scale generator, not
   a prosumer that could plausibly participate in peer-to-peer household
   trading at the sizes this project's data represents. Use the 8 PV buses
   only.

5. **Feasibility-gated reassignment (fixes §2 C/E).** A Stage-3
   ("reliability + grid-aware") reassignment candidate is only accepted if
   the feasibility layer confirms convergence and limit compliance for the
   resulting net injection pattern; otherwise it's recorded as an infeasible
   reassignment attempt — a new, explicit, reportable outcome category, not
   silently discarded or silently approved.

6. **Matched scenarios across policies.** For a given snapshot and seed, all
   three policies start from the identical buyer-request and seller-offer
   draw; only the allocation decision differs. This is what makes "energy
   delivered" and "voltage violations" comparable across Policy 1/2/3 at
   all.

### Optional / explicitly deferred (do not build yet)

- Full multi-day/hourly time series power flow.
- Physical P2P power tracing / proportional-sharing allocation (research
  literature exists for this; not needed at this scope since net-injection
  feasibility is the standard simplification).
- N-1 contingency analysis, protection coordination, transient/dynamic
  effects.
- Cost/economic metrics.
- Real-time/online re-optimization.

---

## 4. Revisiting the reliability threshold

Per the instruction not to pick a threshold because it looks good on the
same scenarios used for final evaluation, and given §1.7's finding that
real-data calibration is currently impossible (zero real "good" days in any
training fold):

**Protocol to use, fixed now, before any grid-outcome run:**

1. Generate a **calibration-only** synthetic draw (new seed(s), e.g.
   101-105, distinct from both the seeds already reported in
   `RESULTS_PHASE_A_B.md` and whatever seeds are later used for the actual
   grid-impact evaluation scenarios).
2. Pick the threshold via a pre-specified rule on that calibration draw's
   ROC curve only — e.g. Youden's J statistic, or "smallest threshold with
   recall ≥ 0.7 on the bad-seller class" (either is acceptable; whichever is
   chosen must be stated before running the grid-impact scenarios, not
   after).
3. **Run a full sensitivity sweep** (e.g. thresholds 0.3/0.4/0.5/0.6/0.7) on
   the actual grid-impact evaluation scenarios, and report the sweep, not
   just the single calibrated value — so a reader can see whether the
   grid-outcome conclusion is robust to the exact threshold or an artifact
   of one lucky cutoff.
4. State explicitly in the paper that the threshold is synthetic-calibrated
   only; real-world calibration is future work pending a longer real
   trade-history window (§1.7).

This keeps the calibration set, the evaluation set, and the final reported
scenarios three genuinely different draws — no step tunes on the data it's
later evaluated against.

---

## 5. Staged implementation plan

| Stage | Builds | Verifies before moving on |
|---|---|---|
| 1 | Allocation-layer data structures (buyer request, seller offer, matched-trade record, unmet-demand ledger) + baseline policy (no gating) | Baseline policy reproduces exactly the published CIGRE MV network (zero behavioral change) when run through the feasibility layer |
| 2 | Reliability-gated policy (Policy 2), threshold fixed per §4 steps 1-2 | Gated policy's unmet-demand bookkeeping sums correctly against requested demand (accounting identity: requested = delivered + unmet, every scenario) |
| 3 | Grid-aware reassignment (Policy 3) with mandatory feasibility recheck | Every accepted reassignment has a logged, passing feasibility-layer run; every rejected one is logged as infeasible, not dropped |
| 4 | Multi-snapshot, multi-seed sweep across all 3 policies + the §4 threshold sensitivity sweep | Matched-scenario check: for a fixed (snapshot, seed), all 3 policies' requested demand and seller offers are byte-identical before allocation diverges |
| 5 | Results writeup | Every reported "improvement" cites both a grid metric and the matching fulfillment-rate number side by side, per §2F |

## 6. Exact tests needed before the full trading experiment begins

1. **Accounting-identity test**: for any allocation output, `requested_MWh
   == delivered_MWh + unmet_MWh` exactly (within floating-point tolerance),
   for every buyer, every scenario. Catches silent demand loss.
2. **Baseline-equivalence test**: Policy 1 (no gating) run through the
   feasibility layer reproduces `results/grid_feeder_baseline.json` exactly
   (same convergence, same voltage/loading numbers) — confirms the new
   allocation layer introduces no accidental change when it's supposed to be
   a no-op.
3. **WKA7-exclusion test**: assert the seller pool used by any policy never
   includes `WKA 7`.
4. **Feasibility-gating test**: construct one deliberately infeasible
   reassignment (e.g. force a seller's offer above its rated capacity) and
   confirm the feasibility layer rejects it and the allocation layer logs it
   as infeasible rather than accepting it.
5. **Matched-scenario test**: for a fixed (snapshot, seed) pair, assert all
   three policies receive identical buyer-request and seller-offer inputs
   before any policy-specific logic runs.
6. **Threshold-leakage test**: assert the calibration seed(s) used to fix
   the §4 threshold are disjoint from the seed(s) used in the final reported
   grid-impact scenarios.

None of these are implemented yet — they're the acceptance criteria the
Stage 1-4 code above must satisfy before trading-policy results are
reported.

---

## Summary

**What this review found**: Phase A's code is methodologically sound where
checked (no leakage, correct metrics, consistent test sets), with one
labeling precision issue (equal/learned-weight scores aren't actually fit
to the predictive task, unlike LR/RF) and one honest statistical caveat
(effective synthetic sample size is ~3 seller identities, not 27 pooled
rows) that should travel with the numbers in the paper. Phase B's proposed
generation-scaling model, verified empirically rather than assumed, **cannot
represent unmet P2P demand** — pandapower's fixed-PQ loads are always fully
served by the slack bus regardless of seller reliability, so "fewer
violations" under that model would never have meant what it needed to mean.
§3 proposes a corrected two-layer model (allocation ledger + feasibility
check) that fixes this, scoped down to snapshots rather than a full time
series, with `WKA 7` excluded from the seller pool on physical-scale
grounds. §4 fixes a leakage-free threshold-selection protocol. No trading
policy has been implemented; §5/§6 lay out what to build and test before
it is.

## Files created or changed in this review

- **Created**: `REVIEW_PHASE_A_B_METHODOLOGY.md` (this file).
- **Changed**: none. No existing source file, formula, or experiment script
  was modified.
- **Not saved**: the verification snippets in §1.1 and §2A were run directly
  and are not persisted as repo files — they were disposable checks, not new
  project infrastructure; happy to save either as a proper test under
  `tests/` if useful going forward (see §6's list, which is a more complete
  version of what should actually be committed).
