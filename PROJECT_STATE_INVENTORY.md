# Project-State Inventory (Phase 1 audit)

Read-only audit of what actually exists in this repository, done before any
new modeling work, per the "RepuGrid roadmap" discussion. Maps every claim in
`README.md` / `paper/*.md` to the exact script, inputs, and output file that
produced it, and flags what's solid vs. what the roadmap assumed but isn't
here. No formulas or code were changed to produce this document.

## 1. Claim → source → output map

| Claim (README / papers) | Source code | Entry point | Output | Status |
|---|---|---|---|---|
| Base-paper consumer/prosumer formulas (Eq. 1-10) | `src/reputation.py` | `experiments/consumer_experiment.py`, `experiments/prosumer_experiment.py` | `results/consumer_fig2_synthetic.png`, `results/consumer_real_data.png`, `results/prosumer_fig3_synthetic.png`, `results/prosumer_real_data.png` | Present, matches paper's quoted equations exactly (checked `journal_paper.md`/`conference_paper.md` Eq. text against `reputation.py` line-by-line — no discrepancy found; the pasted roadmap's "resolve the equation discrepancy" concern does not apply here) |
| Consumer 66.4% / Prosumer 25.7% in [0,1] under base formula | `src/reputation.py` + real data | `experiments/unified_results_table.py` (Table 1) | `results/unified_results_table.md` | Reproducible — script recomputes from raw data each run, not cached |
| Bounded reformulation, 100% in [0,1] | `src/reputation_v2.py` | `experiments/improved_experiment.py` | `results/improved_real_data.png`, Table 1 | Present and reproducible |
| Learned weights (wc1=1.0, wp1=0.6) vs. 0.5/0.5 baseline | `src/weight_optimizer.py` | `experiments/improved_experiment.py` | `results/weight_optimization.png`, Table 2 | Present. **Important nuance**: the "independent stress proxy" (`consumer_stress_components`/`prosumer_stress_components` in `weight_optimizer.py`) is a *different functional shape* of the **same raw per-node telemetry** (peak current, momentum) the score itself uses — not an independent grid-network measurement. It avoids circularity in the weight-fitting sense, but it is not evidence about actual multi-participant grid state (see §3). |
| Bootstrap robustness of learned weights | `src/bootstrap.py` | `experiments/statistical_rigor_experiment.py` | `results/weight_bootstrap.png` | Present, CIs reported honestly (wide for prosumer/trade, tight for consumer `wc1` and `w_dispute`) |
| Trade-reliability layer (4 indicators) + archetype separation | `src/trade_reliability.py`, `src/trade_simulator.py` | `experiments/trade_reliability_experiment.py` | `results/trade_reliability_archetypes.png`, `results/trade_reliability_real_data.png`, Table 3 | Present. Explicitly designed as **independent of** grid-behavior reputation (`trade_reliability.py` docstring: "the two scores are kept separate by design") — i.e. there is currently no code path, claim, or evidence anywhere connecting trade reliability to grid outcomes. This is the real gap, not an oversight (see §3). |
| Real-data trade-reliability demo (2/5 buses usable) | same as above | same | Table 5 in `unified_results_table.md` | Present, correctly caveated (cancellation/dispute have no real ground truth, stated explicitly) |
| Blockchain: 18/18 tests passing, Python/Solidity cross-validated | `blockchain/contracts/*.sol`, `blockchain/test/*.test.js` | `npx hardhat test` | `results/blockchain_gas_costs.json` | **Minor discrepancy found**: `grep -c "it("` over both test files counts 19 `it()` blocks (7 + 12), not 18. Likely one is nested/skipped or the count moved since the README line was written — not investigated further here; worth a `npx hardhat test` rerun before quoting "18" again in a paper revision. |
| Gas-cost table | `blockchain/scripts/measureGas.js` | — | `results/blockchain_gas_costs.json` | Present |
| Cost-benefit model (Eq. 11-14) | `src/cost_model.py` | `experiments/cost_benefit_experiment.py` | `results/cost_benefit.png` | Present, not otherwise referenced in the roadmap discussion |
| Papers | `paper/journal_paper.md`, `paper/conference_paper.md` | — | — | Drafts present; claims cross-checked against Tables 1-2 and found consistent — the papers do **not** currently claim that trade reliability improves grid outcomes (they correctly keep that claim scoped to the bounded-reputation + weight-learning result, which has proxy-based evidence) |

**Housekeeping note:** `src/reputation.py` still exists in the current tree — a prior handover note claiming it was deleted does not match current state. `data/processed/` is empty; all experiments recompute from `data/raw/` each run (slower but means nothing here can silently go stale).

## 2. What does *not* exist (the roadmap's assumed infrastructure)

Checked and confirmed absent, not just unused:
- No power-flow / network simulation library anywhere (`requirements.txt` has only pandas/numpy/matplotlib/openpyxl/xlrd; grepped all `.py` files for pandapower/opendss/pypsa — zero hits).
- No IEEE 13-node (or any) power-flow model with actual bus voltages/line limits. The "13-bus" dataset used here (`prosumer_13bus.xlsx`) is **load/generation telemetry only** — no line impedances, no topology beyond a bus index, no voltage solution.
- No file or reference to a "RepuGrid" project name, and no `REPOGRID_HANDOVER_REPORT` file, anywhere in this directory.
- No trading/matching mechanism where reputation decides which trades proceed — pricing (Eq. 5/10) adjusts the *price* of a trade that already happens; it doesn't select *counterparties* or *allocate* energy.

This isn't a gap in diligence — `src/trade_reliability.py` says explicitly it was *designed* to stay independent of grid-behavior reputation. The pasted roadmap's "grid-impact experiment" (reputation → trading decision → power-flow outcome) is genuinely new work, not something to recover from an earlier session.

## 3. Decision: is the grid-impact power-flow experiment worth building?

You asked me to decide this on the merits: build it only if it's actually
necessary to support the specific claim "trade reliability also improves the
grid," skip it if it's scope creep beyond that goal.

**My call: it's necessary, scoped narrowly.** Reasoning:

- Right now there is *zero* evidence, of any kind, connecting trade
  reliability to grid outcomes — not weak evidence, none, because the two
  were deliberately kept separate. If that claim is going into a paper, it
  needs at least one experiment, however small.
- The *existing* "grid stress" evidence (Table 2) is a per-participant proxy
  built from the same telemetry the score already sees. It cannot support a
  claim about the grid as a *system* (voltage interactions between multiple
  simultaneous trades on a shared feeder) — that requires an actual network
  solve, because single-node proxies can't capture multi-participant
  interaction effects by construction.
- But a full research-grade feeder study is overkill for what's being asked.
  The minimal defensible version: use `pandapower` (pure-Python, MIT-licensed,
  has built-in standard test feeders — no new data collection needed), pick a
  small radial network, map trade-reliability-filtered vs. unfiltered
  participant sets onto it as load/generation scenarios, run AC power flow,
  and compare a voltage-violation metric between "trades proceed regardless
  of reliability" vs. "trades gated by trade-reliability score" — matching
  conditions otherwise. That's a single new module plus one experiment
  script, not a new subsystem.

I have **not** started building this yet — flagging the plan here first.
Before I write any of it, two things would change the scope materially:

1. **Trade-reliability gating only, or the full combined-score (Model
   A/B/C) comparison from the pasted roadmap too?** The narrow version
   (reliability-gated vs. ungated trading) directly answers your stated
   question with the least new code. The full three-model comparison is
   more thorough but roughly triples the design surface (needs the
   fixed-weight and ML-enhanced combination models specified first, which
   nothing here does yet).
2. Scope of the feeder: reuse the existing 13-bus *topology* (so results
   stay connected to the dataset already in this project) by assigning
   plausible impedances to it, or use a stock `pandapower`/`pandapower.networks`
   test case (faster to get running, less tied to "your" data).

I'd default to **narrow scope + reused 13-bus topology** unless you'd rather
go broader, but given the size of this decision I'd rather confirm than
guess silently.

## 4. Recommended immediate next step

Resolve §3's two open sub-questions, then build the grid-impact experiment
as a self-contained addition (new `src/grid_simulator.py` or similar +
`experiments/grid_impact_experiment.py`), without touching any of the
existing validated modules. Nothing else in this inventory blocks that work.
