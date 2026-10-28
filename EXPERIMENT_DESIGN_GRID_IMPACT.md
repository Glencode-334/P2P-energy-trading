# Experiment Design: Does Trade Reliability Improve Grid Outcomes?

Design-only document, written before any simulation code, per the review
that found two issues with the first proposal: (1) this project's "13-bus"
dataset has no electrical parameters to reuse, and (2) a naive gating
experiment risks confusing "less energy traded" with "better grid outcome."
Both are addressed below. Nothing here is implemented yet.

## 0. Two questions this project has been conflating

1. **Predictive validity**: can a reliability score forecast whether a
   participant will actually fulfill a future commitment?
2. **Grid-impact validity**: if trading decisions use that score, does the
   resulting pattern of energy injection/withdrawal leave the network in a
   better state?

`src/trade_reliability.py` only ever addressed (1), and on synthetic/limited
real data. The project has never attempted (2). They need separate
experiments — a model that predicts reliability well can still be routed
onto the grid in a way that helps or hurts it, depending on *where* the
reliable participants happen to sit electrically.

## Phase A — Predictive validity of the reliability mechanism

**Target**: whether a seller fulfills a *future* trade window (held-out in
time), defined from `window_reliability_score`'s own components — e.g.
binary "accuracy ≥ 0.9 and not cancelled" for the next window, predicted
from *only* that seller's windows strictly before it.

**Candidates compared** (same target, same leakage-free split):
1. Equal-weight trade-reliability score (`TradeWeights(0.25,0.25,0.25,0.25)`)
2. Learned-weight score (`optimize_trade_weights`, current project method)
3. Logistic regression on the four raw indicators
4. Random forest on the four raw indicators
5. Baseline: previous-window outcome repeated ("last observed behavior
   persists")

**Split**: by seller identity and by time — a seller's early windows train,
later windows test; no seller's windows appear on both sides if avoidable
given the small-n real data (14 seller-day records), otherwise time-based
split within seller with this limitation stated explicitly.

**Metrics**: AUC or accuracy against the baseline, calibration (does a 0.8
score mean ~80% actually deliver), and whether learned/ML methods actually
beat the trivial persistence baseline — if they don't, that's a reportable
finding, not a failure to hide.

**Why this matters before Phase B**: if no method here beats the baseline,
there's no point routing trades by a score that doesn't predict anything —
Phase B would just be measuring noise.

## Phase B — Grid-impact experiment

### B1. Feeder choice

**Decision: use `pandapower.networks.create_cigre_network_mv(with_der="pv_wind")`**
(the CIGRE Task Force C6.04.02 medium-voltage benchmark network, built into
pandapower), not the project's own "13-bus" dataset and not an invented
IEEE-13 topology.

Why: it's a published, citable, reviewer-recognizable benchmark with real
line R/X, transformer data, and documented voltage limits out of the box —
exactly the "defensible baseline" the review called for. It also ships with
PV and wind DER buses already positioned, which maps naturally onto
consumer vs. prosumer roles without inventing placement. This repo's own
13-bus dataset is kept as the *source of load/generation time-series
shapes* (see B2), not as the network topology — those are two different
things and the dataset only ever had the first one.

**Open choice, flagging rather than deciding silently**: CIGRE MV has ~15
buses, more than enough prosumer slots, but far more sellers than the
project's real trade-reliability data provides (14 seller-day records
total). Scenarios will need to reuse/resample that limited real data across
multiple bus assignments, which must be reported as a limitation, not
hidden.

### B2. Populating the feeder

- Map each CIGRE MV load bus to either a "consumer" or "prosumer" role
  (prosumer = one of the network's existing PV/wind DER buses).
- Draw each simulated participant's demand/export shape from the existing
  real datasets (`data/raw/consumer/*.xls*`, `data/raw/prosumer/prosumer_13bus.xlsx`),
  scaled to the CIGRE bus's rated capacity — reusing real *behavioral*
  data without pretending it's the network's electrical data.
- Trade-reliability history per simulated seller comes from the existing
  `trade_simulator.py` archetypes (reliable / flaky / strategic-canceller),
  assigned to buses by a documented, fixed rule stated before any result is
  seen (e.g. round-robin by bus index) — never chosen after looking at which
  assignment makes a policy look best.

### B3. Trading policies compared (staged, per the review's incremental plan)

| Stage | Policy | What it isolates |
|---|---|---|
| 1 | Feeder + power-flow validation only (no trading logic) | Network model is solvable and sane before anything else is layered on |
| 2 | **Baseline**: all requested trades proceed regardless of reliability | Reference point |
| 3 | **Reliability-aware**: trades below a reliability threshold are rejected, requester gets no substitute | Isolated effect of reliability gating alone |
| 4 | **Reliability + grid-aware**: rejected/low-reliability demand is reassigned to an alternative available seller when one exists (not just dropped), and bus-level headroom is considered before accepting a trade | Whether grid-aware routing adds value beyond gating alone, via explicit ablation against Stage 3 |

Stage 4 is the one that directly answers "does using reliability *and*
network information improve things beyond reliability alone" — without it,
Stage 3 alone cannot separate "fewer violations" from "less energy moved."

### B4. The confound the review flagged, and how it's handled

Gating alone will almost always show fewer violations simply by moving less
energy. To make that visible instead of hidden, **every scenario reports
energy-delivered and unmet-demand alongside the grid metrics**, and no
result is described as "improvement" unless delivered-energy is held
approximately equal across compared policies (via Stage 4's reassignment
step) or the energy/violation trade-off is reported explicitly as a
trade-off, never collapsed into a single "better" verdict.

### B5. Metrics (primary, every stage)

- Voltage violation magnitude/duration (bounded J_V-style metric, now from
  actual `pandapower` bus voltage results, not a proxy)
- Line/transformer loading violations
- Network losses
- Energy successfully delivered vs. requested (fulfillment rate)
- Unmet demand
- Transaction/trade failure rate
- Wall-clock cost of the simulation (cheap to report, useful for the
  paper's existing performance-analysis section)

### B6. Scenarios, seeds, uncertainty

- Multiple random seeds for archetype-to-bus assignment and for any
  stochastic demand sampling; report distributions, not single runs.
- At least one sensitivity sweep over the reliability threshold (Stage 3/4),
  since the threshold is a free parameter that could otherwise be tuned
  after seeing results.
- A power-flow non-convergence (infeasible scenario) is recorded as an
  explicit outcome category, not silently dropped from the averages.

### B7. Claims this experiment can and cannot support

**Can support**: under a documented benchmark feeder, defined demand/supply
scenarios drawn from this project's real data, and a stated trading policy,
reliability-aware (and reliability+grid-aware) trading changes [specific
metrics] relative to ungated trading, with the direction and size reported
honestly including where it doesn't help.

**Cannot support**: that this generalizes to an arbitrary real distribution
network, that cancellation/dispute behavior (never measured in real data
anywhere in this project) drives any observed effect, or that the result is
a deployable guarantee rather than a simulation-based finding under stated
assumptions. These limits go in the paper's limitations section verbatim,
not softened.

## What happens next

This is a spec, not code. Before writing `src/grid_simulator.py` /
`experiments/grid_impact_experiment.py`:

1. Phase A (predictive validity) is small, self-contained, and uses only
   existing data — it can start immediately and doesn't depend on any
   feeder decision.
2. Phase B Stage 1 (feeder + power-flow validation) is the first new
   infrastructure; it only requires adding `pandapower` to
   `requirements.txt` and confirming the CIGRE MV network solves under
   baseline conditions — no trading logic yet, so it's a safe, cheap first
   commit to review before Stages 2-4 build on it.
