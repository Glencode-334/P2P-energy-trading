# P2P Allocation Model Specification (Revision 4)

Resolves one substantive modeling error (the Policy 3 fulfillment claim
was mathematically wrong for the primary scenario) and two
reproducibility/wording gaps found on review of Revision 3. **Design
document only. No source code, formula, or trading logic was changed to
produce this revision.**

**What changed from Revision 3, in one line each:**
- §5 now proves, algebraically, that **Policy 3 cannot improve fulfillment
  over Policy 2 under the primary 100%-subscription scenario** — spare
  capacity is always exactly zero. This was wrong in every earlier revision
  and is corrected everywhere it was implied otherwise (§3, §9).
- §6 replaces "layered on top of" with an exact, unambiguous
  seed-derivation formula; specifies precisely what initializes an RNG and
  how calibration and evaluation seeds stay numerically disjoint.
- §4 adds explicit required wording for the ±5% p.u. assumption, and what
  to do if the original CIGRE limits are never obtained.
- §8/§9 updated to match: two new acceptance tests (100% strict-equality,
  50% measured-not-assumed), corrected claim lists, and the readiness
  verdict is now **unblocked**.

---

## 1. Three distinct outcomes (unchanged)

**P2P transaction fulfillment** — settlement/ledger only, never a claim
about which electrons reached which buyer. **Total customer demand
served** — always 100%, confirmed empirically. **Electrical grid
outcomes** — functions of net bus injections only. Units and accounting
identities unchanged from prior revisions, not repeated here.

---

## 2. Seller identity and aggregation (unchanged)

One simulated seller = one whole CIGRE DER bus, one reliability history,
never a household — forced by data granularity. Curtailment acts on a
whole bus; every reported result carries the resulting upper-bound
caveat. Buses sharing an archetype draw independent seeds (exact formula
in §6, replacing Revision 3's "layered on top of" phrasing).

---

## 3. Two baselines, and the corrected policy-comparison logic

Benchmark-validation baseline (BVB — unmodified published network, Stage
1, never compared numerically to any policy) and matched-snapshot baseline
(MSB — snapshot-substituted generation, no gating/curtailment/
reassignment, the actual zero-policy reference) are unchanged from
Revision 3.

**Corrected**: the Policy 2 vs. Policy 3 row.

| Comparison | Tests | Expected result |
|---|---|---|
| BVB vs. MSB | Plausibility check only | Not a policy claim either way |
| MSB vs. Policy 0 | Effect of the gating *decision* alone, no physical consequence | Identical physical injections and outputs |
| Policy 0 vs. Policy 2 | Effect of the curtailment assumption, rejection pattern held fixed | The only comparison that may legitimately show a grid-metric difference |
| Policy 2 vs. Policy 3, **at 100% subscription (primary scenario)** | Whether reassignment changes anything | **Proven identical — ledger *and* grid metrics, not just grid metrics** (§5 derivation). Reassignment is a mathematical no-op here, not merely physically inert. |
| Policy 2 vs. Policy 3, **at 50% subscription (sensitivity scenario)** | Whether reassignment improves fulfillment when spare capacity actually exists | Grid metrics still identical (physical dispatch argument from Revision 1 §2 still holds); fulfillment-rate difference must be **measured**, not assumed, and may be zero, small, or larger depending on how much rejected demand vs. spare capacity exists in the drawn scenario |

---

## 4. Allocation and dispatch model, plus required wording for the voltage-limit assumption

Capacity constraint, no-double-counting substitution rule, the retracted
loading-direction monotonicity claim, and the convergence-vs-feasibility
split are unchanged from Revision 2/3.

**New — required wording, not just a stated assumption.** ±5% (0.95-1.05
p.u.) remains the evaluation band — it is **not** blocked on obtaining the
original CIGRE Task Force C6.04.02 report, and implementation may proceed
using it now. But every result that cites it must use wording of this
form, not an unqualified "grid limit violation":

> "N voltage points fall outside the **assumed** ±5% (0.95-1.05 p.u.) band,
> adopted as a conventional MV steady-state criterion. This is a stated
> study assumption, not a confirmed property of the CIGRE MV benchmark —
> no benchmark-specific limit documentation was located."

**If the original CIGRE source is later obtained** and its stated limits
differ from ±5%: rerun the affected results under the confirmed limits and
report both the originally-assumed-band numbers and the corrected-band
numbers side by side, labeled by source — never silently replace one with
the other in a way that erases which number was computed under which
assumption.

---

## 5. The Policy 3 fulfillment derivation (the required correction)

### Setup

Primary scenario: same-bus self-matching, 100% subscription — the
co-located buyer for seller $s$ requests $\text{Requested}_{b(s),s,t} =
\text{Offered}_{s,t}$ (§6 of Revision 3). The reassignment rule (unchanged
from Revision 3 §5) offers a rejected buyer's unmet request to other
*accepted* sellers' **spare capacity**:

$$\text{Spare}_{s',t} = \text{Offered}_{s',t} - \sum_{b'} \text{SettlementCredit}_{b',s',t}$$

### Derivation

For any **accepted** seller $s'$ (the only sellers eligible as
reassignment candidates — rejected sellers are skipped by the rule
itself):

$$\text{SettlementCredit}_{b(s'),s',t} = \min(\text{Requested}_{b(s'),s',t}, \text{Offered}_{s',t}) = \min(\text{Offered}_{s',t}, \text{Offered}_{s',t}) = \text{Offered}_{s',t}$$

because the co-located buyer's own request already equals 100% of that
seller's offer. Before any reassignment is even attempted, the co-located
buyer alone has already claimed the seller's **entire** capacity. Therefore:

$$\text{Spare}_{s',t} = \text{Offered}_{s',t} - \text{Offered}_{s',t} = 0$$

**This holds for every accepted seller, every snapshot, unconditionally —
it follows from the 100%-subscription rule alone, independent of which
archetypes, which snapshot, or which threshold is in play.** Every
reassignment candidate the rule could ever offer a rejected buyer's
request to has exactly zero spare capacity. The reassignment rule
therefore assigns exactly 0 kWh in every case, under the primary scenario,
always.

**Consequence, stated plainly where it was previously stated wrongly**:
under the primary 100%-subscription scenario, **Policy 3's ledger is
identical to Policy 2's ledger** — not merely "the physical dispatch is
identical" (which was already correctly derived in Revision 1), but the
**fulfillment rate is identical too, with no improvement**. Reassignment
is a complete no-op in the primary scenario: zero sellers ever receive a
reassigned request, zero kWh are ever reassigned, by construction of the
100%-subscription rule, not by chance.

### Small worked check (illustrative numbers, confirming the algebra)

Seller "PV-reliable" offers 15 kWh; its co-located buyer requests 100% =
15 kWh; accepted, so SettlementCredit = 15 kWh. Spare = $15-15=0$. A
rejected buyer elsewhere requesting 8 kWh is offered to PV-reliable under
the reassignment rule, finds 0 spare, and remains fully unmet — exactly as
it would under Policy 2 with no reassignment step at all. This replaces
Revision 1's worked Example 3, which incorrectly implied PV-reliable had 5
kWh of spare capacity available — that example assumed a subscription
level below 100% without saying so, which is exactly the error this
derivation corrects.

### Fulfillment-rate metric — exact definition (not previously pinned down)

Referenced informally in every prior revision without a formal
numerator/denominator. Defined now:

$$\text{FulfillmentRate}_t = \frac{\sum_{b,s} \text{SettlementCredit}_{b,s,t}}{\sum_{b,s} \text{Requested}_{b,s,t}}$$

— a **ratio of summed kWh**, over every buyer-seller pair in the
scenario, **not** a mean of per-pair ratios. This matches the project's
own existing, documented convention (`trade_reliability.py`'s
`delivery_accuracy_ratio`/`window_reliability_score` already chose
ratio-of-sums over mean-of-ratios specifically to avoid small-denominator
noise from near-zero individual requests) — used here for the same
reason, not a new choice. Units: kWh/kWh, dimensionless, in $[0,1]$.

**Rejected sellers' unmet requests are *not* excluded from the
denominator.** A rejected seller's co-located buyer's `Requested` amount
still counts in $\sum \text{Requested}_{b,s,t}$; it contributes 0 to the
numerator unless reassignment fills it. Excluding unmet requests from the
denominator would remove exactly the cases that failed and inflate the
metric artificially — the opposite of what it's meant to measure.

**Policy 2 and Policy 3 share the same denominator for a matched scenario
by construction**, not by a separate check: the matched-input acceptance
test (test 10) already requires `Requested` to be byte-identical across
all four runs for a given snapshot, before any policy-specific logic
(including reassignment) runs. Only the numerator can differ between
Policy 2 and Policy 3.

**Primary vs. supplementary**: the energy-weighted ratio above is
**primary**. A **buyer-level full-fulfillment rate** (fraction of buyers
with `Unmet = 0`, i.e. a count of buyers, not a sum of kWh) may be
reported **supplementarily** alongside it — it answers "how many buyers
got everything," a different and secondary question from "how much energy
got through."

### What this means for the study's stated purpose

Under the primary scenario, this experiment **cannot demonstrate that
reassignment improves fulfillment** — the allocation equations make that
outcome impossible, not merely unlikely. The reassignment mechanism's
*only* chance to show any effect at all is the **50%-subscription
sensitivity scenario**, where accepted sellers retain genuine spare
capacity ($\text{Spare}_{s',t} = 0.5 \times \text{Offered}_{s',t} > 0$).
Even there, whether reassignment meaningfully improves fulfillment depends
on how much rejected demand exists relative to how much spare capacity
exists in the specific drawn scenario — **this must be measured when the
experiment runs, never assumed in either direction.**

---

## 6. Reproducible random-number generation (replaces Revision 3's ambiguous phrasing)

### Three generation procedures, each fully specified, each independently deterministic

**(a) Bus-to-archetype assignment** — no randomness at all. Fixed,
ascending-bus-index round robin: bus 3→`reliable`, 4→`flaky`,
5→`strategic_canceller`, 6→`reliable`, 8→`flaky`, 9→`strategic_canceller`,
10→`reliable`, 11→`flaky`. This step never touches an RNG.

**(b) Evaluation-population generation** — for each of the 8 eligible
buses, call `trade_simulator.archetype_trades(archetype, n_days=30,
seed=bus_seed)` **exactly once**, where

$$\text{bus\_seed} = 50000 + \text{bus\_index}$$

(master value 50 → multiplied by 1000 and added to the bus index, e.g.
bus 3 → seed 50003, bus 8 → seed 50008). **This seed value is what
`archetype_trades` passes directly to `np.random.default_rng(seed)`
internally** — it is not a value anything else is "layered on top of";
each bus's trajectory comes from exactly one `default_rng` instance,
initialized with exactly this one integer. The resulting 8 trajectories
(30 days × 13 daylight hours each) together form the evaluation
population; snapshot selection (max/min aggregate generation, Revision 3
§6) is a deterministic function of this fixed population, so repeating
the whole procedure with the same bus-assignment rule and the same master
value 50 reproduces byte-identical trajectories and therefore an
identical snapshot selection, every time.

**(c) Threshold-calibration data generation** — independent of (b)
entirely. For each calibration seed $c \in \{101,102,103,104,105\}$, call
`archetype_trades(archetype, n_days=30, seed=c)` **for all three
archetypes** at that seed value (reusing exactly the pattern already
implemented in `experiments/reliability_prediction_experiment.py`'s
`run_synthetic_multiseed`, with seeds 101-105 substituted for its existing
0-4 to stay disjoint from the already-reported Phase A results).

**Correction to a claim in Revision 4**: that version stated these fifteen
`default_rng` instances (3 archetypes × 5 seeds) are independent of each
other. **Checked directly, this is only half true.** Reproducibility holds
(the same seed always reproduces the same trajectory) — but **the three
archetypes within one calibration seed are not statistically independent
of each other**, because each one is initialized with the *identical*
integer `c`. Confirmed empirically at seed 101: the very first raw draw
(`np.random.default_rng(101).random()`) is bit-identical across archetype
instances (`0.9435...` for both checked), and the three archetypes'
`cancelled` outcome stays identical across all 390 day/hour slots 63% of
the time, with the first divergence only at slot 11. (That 63% figure is
close to what independence alone would predict given these archetypes'
generally low cancellation probabilities — base-rate similarity, not
excess correlation, likely explains most of it for *that specific* flag —
but the underlying bit-stream coupling itself is a demonstrated fact, not
an inference, and could matter more for other draws not individually
checked here, e.g. the accuracy-ratio draw.)

**This is the project's existing, already-used methodology** (identical to
how `run_synthetic_multiseed` was already run and reported in
`RESULTS_PHASE_A_B.md`'s 5-seed robustness table), carried forward here
for consistency rather than changed. No bias in any reported point
estimate is demonstrated by this coupling — only a reduction in effective
independence, which `REVIEW_PHASE_A_B_METHODOLOGY.md` §1.6 already flagged
from a different angle ("effective sample size is closer to 3 than 27").
This finding sharpens that existing caveat rather than overturning it:
the 3 archetypes are not only 3 generating processes rather than 27
independent samples, some of their similarity is also literally shared
randomness, not just shared structure. **No change to the seed-derivation
formula is recommended** — only this explicit documentation, in place of
the earlier, overstated independence claim.

**Contrast with (b)**: the evaluation population has no equivalent
coupling — every bus uses a *different* seed (`50000 + bus_index`), so the
8 bus-trajectories are genuinely independently seeded, unlike the
calibration archetypes within one seed.

### Disjointness, by direct inspection, not by argument

- Evaluation bus-seeds: $\{50003,50004,50005,50006,50008,50009,50010,50011\}$.
- Calibration seeds: $\{101,102,103,104,105\}$.
- Bus-assignment rule: uses no seed at all.

These three sets share no element. No additional argument is needed
beyond listing them, which is why they're listed here in full rather than
described abstractly.

---

## 7. Reliability threshold protocol (unchanged, cross-referenced to §6)

Positive class `label=1` ("good"); gating rejects below threshold.
False-rejection / missed-failure tracked separately. Threshold fixed via
Youden's J on the §6(c) calibration data; swept over
$\{0.3,0.4,0.5,0.6,0.7\}$ on the §6(b) evaluation population separately
from the calibrated headline value. Scope limit unchanged: every
conclusion is scoped to the synthetic conditions evaluated; real-data
predictive validity remains inconclusive and out of scope for grid-impact
claims; no claim is made that reputation management alone (absent the
curtailment assumption) affects grid outcomes.

---

## 8. Acceptance tests (updated — two new, numbering continued from Revision 3)

1-11. Unchanged from Revision 3 (ledger identity, no over-crediting,
matched-injection equivalence, MSB vs. Policy 0 equivalence, Policy 2 vs.
Policy 3 *dispatch* equivalence, no cross-seller leakage,
convergence/feasibility separation, seed disjointness, BVB/MSB
non-equivalence not asserted, matched-input test, reassignment-rule
determinism).

12. **100%-subscription ledger equivalence (new, required by this
    revision)**: assert Policy 3's full ledger (`SettlementCredit` and
    `Unmet`, every buyer-seller pair) is **identical** to Policy 2's under
    the primary scenario — not just dispatch (test 5), the ledger itself.
    A difference here means the reassignment rule or the 100%-subscription
    rule was implemented incorrectly, per §5's derivation.
13. **50%-subscription capacity and determinism (new, required by this
    revision)**: at 50% subscription, assert (a) the capacity constraint
    $\sum_b \text{SettlementCredit}_{b,s,t} \le \text{Offered}_{s,t}$ still
    holds for every seller, (b) the reassignment rule is still
    deterministic given the same inputs (rerun of test 11 at this
    subscription level), and (c) **report**, as a measured quantity with
    no assumed sign, $\text{FulfillmentRate}(\text{Policy 3}) -
    \text{FulfillmentRate}(\text{Policy 2})$ using the exact ratio-of-sums
    definition above (same shared denominator per test 10) — this is data
    to collect, not a pass/fail assertion, since §5 explicitly does not
    predict its value.
14. **Reproducibility (new)**: rerunning §6(b)'s evaluation-population
    generation twice with the same bus-assignment rule and master value 50
    produces byte-identical per-bus trajectories and an identical selected
    snapshot pair.

---

## 9. Required output

### 9.1 Policy/baseline comparison table (corrected)

| Run | `sgen.p_mw` source | `load.p_mw` source | Gating (ledger) | Curtailment (physical) | Reassignment (ledger) | Compared against | Supports a causal claim? |
|---|---|---|---|---|---|---|---|
| **BVB** | Published CIGRE nameplate | Published CIGRE nameplate | No | No | No | Nothing (standalone) | No |
| **MSB** | §6(b) snapshot-substituted | Published CIGRE nameplate, unmodified | No | No | No | Policy 0 | No (it's the reference) |
| **Policy 0** | Same as MSB | Same as MSB | Yes | No | No | MSB | Yes — ledger-only effect (expected null) |
| **Policy 2** | Same as MSB, rejected → 0 | Same as MSB | Yes | Yes | No | Policy 0 | Yes — **the only legitimate source of a grid-metric difference** |
| **Policy 3 (100%, primary)** | Identical to Policy 2 | Same as MSB | Yes | Yes | Yes, but **proven to assign 0 kWh** | Policy 2 | Confirms §5's derivation — tests that the implementation matches the proven no-op, not a claim of improvement |
| **Policy 3 (50%, sensitivity)** | Identical to Policy 2 under 50% subscription | Same as MSB | Yes | Yes | Yes, genuinely active | Policy 2 (under 50%) | Yes — measures whether reassignment improves fulfillment when spare capacity exists; sign not predetermined |

### 9.2 Claims the experiment can legitimately test (corrected)

- Whether reliability gating plus the stated curtailment assumption
  changes grid voltage/loading/loss metrics relative to MSB, under the
  synthetic conditions and two (plus one labeled stress) snapshots
  evaluated (Policy 0 vs. Policy 2).
- Whether that effect is attributable to the curtailment assumption
  specifically rather than gating logic alone (MSB vs. Policy 0, predicted
  null).
- Whether the 100%-subscription primary scenario produces the
  mathematically required Policy 2 = Policy 3 outcome (a confirmatory
  test of the implementation, not a discovery).
- **Whether reassignment improves P2P fulfillment under 50% subscription**
  — genuinely measurable, sign not predetermined, reported as its own
  sensitivity result.
- Whether conclusions are sensitive to the exact reliability threshold
  (the §7 sweep).

### 9.3 Claims it cannot test with the available data (corrected)

- **That reassignment improves fulfillment under 100% (primary)
  subscription** — this is not a data limitation but a mathematical
  impossibility under the stated allocation rule (§5); the experiment
  cannot and must not claim otherwise regardless of what any particular
  run shows (any run showing otherwise would indicate an implementation
  bug, not a finding).
- Real-world predictive validity or real-world grid impact (unchanged —
  Phase A inconclusive, real data excluded from grid-impact stage).
- General, competitive, price-based P2P market allocation efficiency
  (unchanged — same-bus matching and the fixed reassignment rule are
  limited prototypes, not market-design evidence).
- Household-level targeting (unchanged — whole-bus is the seller unit).
- That reputation management alone, without the curtailment assumption,
  causes any grid effect (unchanged — MSB vs. Policy 0 is the evidence
  against this).
- Generalization beyond this one benchmark feeder and these snapshots
  (unchanged).

### 9.4 Implementation-readiness verdict (updated)

**Ready to implement.** The one substantive blocker — the incorrect
implication that Policy 3 would show a fulfillment improvement under the
primary scenario — is resolved by the §5 derivation and corrected
everywhere it appeared. No remaining technical or mathematical
contradiction was found in this revision.

**Remaining items for your input (preference, not blockers):**
1. Whether ±5% p.u. should be replaced if the original CIGRE Task Force
   C6.04.02 report's limits become available (§4 specifies exactly how to
   report both versions if this happens later — implementation does not
   wait on this).
2. Whether the 50%-subscription sensitivity run is standard practice on
   every result or only on request.
3. Whether the optional stress scenario (Revision 3 §6) appears in the
   eventual writeup, given it is explicitly non-representative.
4. Confirmation of the exact seed values in §6 (master value 50; bus_seed
   = 50000 + bus index; calibration seeds 101-105) as the fixed convention
   going forward.

## Files created or changed

- **Changed**: `P2P_ALLOCATION_MODEL_SPEC.md` (this revision).
- **Changed**: none in `src/` or `experiments/`. No formula, allocation
  code, or trading logic was implemented or modified.
