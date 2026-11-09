# Bounded and Trade-Aware Reputation Management for Peer-to-Peer Energy Trading

**Document type:** Journal paper (full-length, IEEE journal conventions — comparable in scope/length to the base paper's own venue, IEEE Open Access Journal of Power and Energy). For the condensed conference version, see `conference_paper.md`.

**Status:** working draft, content-complete, not yet in a specific venue's LaTeX/Word template. Figures referenced by path under `results/`; full regeneration via `experiments/unified_results_table.py`.

---

## Abstract

Blockchain-based reputation schemes for peer-to-peer (P2P) energy trading score participants from smart-meter telemetry rather than subjective ratings. We implement a recent multi-parameter scheme [1] as published and evaluate it on metered data from eight Portuguese households and on a public, simulated 13-bus scenario dataset that substitutes for the scheme's own simulated prosumer data, which is not publicly available. Its score leaves the valid [0,1] range 33.6% of the time for consumers and 74.3% for prosumers (observed minima -1.08 and -0.89), which its threshold-based pricing cannot interpret; a bounded reformulation stays in range by construction. Testing whether the scheme's arbitrary weights can be learned — against measured voltage sag and power-flow voltage impact, neither an input to the score, held out by participant — gives a mixed answer. Weighting consumers on peak current improves within-household rank agreement with voltage stress (Spearman 0.05 to 0.32) but reverses the ranking between households (-0.40), because voltage stress depends on network position; prosumer weights do not generalize. We therefore give [1]'s unspecified distance term a measurable definition: each meter estimates its own network impedance from its voltage response to its own current steps. Replacing peak current with the household's own voltage drop reverses the between-household ranking (-0.44 to +0.34 on later, unseen days, in every robustness setting), though eight households cannot establish this statistically; impedance alone ranks voltage stress better still (+0.77), which raises a fairness question for any reputation used in pricing. To address a trust problem [1] does not cover — whether a seller will honor a trade — we add a trade-reliability score and a predictive gate that refuses offers from sellers forecast to fail, evaluated end to end with a settlement ledger kept structurally separate from physical dispatch, and AC power flow on the CIGRE MV benchmark feeder. On a synthetic seller population, the gate out-ranks a persistence baseline (held-out AUC 0.93 vs. 0.86) but barely improves accuracy; a two-snapshot test suggesting the gate is insensitive to its threshold is reversed by scanning all 377 slots (19 of 29 days threshold-sensitive); and enforcing the gate makes the grid slightly worse in every slot — lower voltages, higher losses — because the rejected offers were offsetting load. Reliability filtering protects buyers at a physical cost to the grid. Both reputation scores are implemented as access-controlled Solidity smart contracts, cross-validated against the Python reference implementation (18/18 tests), with measured gas costs.

**Index Terms —** Blockchain, peer-to-peer energy trading, power flow, prosumer reputation, reliability prediction, smart grid 2.0, trade reliability.

---

## I. Introduction

Smart Grid 2.0 enables consumers and prosumers to trade energy directly, without a central retailer mediating every transaction [2], [3]. This decentralization raises a trust problem on two distinct levels. First, uncoordinated participant behavior — irregular peak demand, excessive solar export concentrated at a few nodes — degrades grid stability, and a reputation mechanism is needed to identify and incentivize grid-friendly behavior [4]. Second, and separately, a P2P market is still a market: a seller can promise 5 kWh and deliver less, deliver late, or cancel outright, and buyers currently have no mechanism to identify reliable trading partners before committing to a transaction.

Yapa et al. [1] address the first problem with a multi-parameter, blockchain-executed reputation scheme: consumer reputation is a weighted function of peak current and consumption deviation from a benchmark; prosumer reputation is a weighted function of a voltage-rise "momentum" term and net export ratio; both feed a moving-average update and a 95%-threshold pricing rule, computed by smart contracts for transparency and tamper-resistance. The scheme explicitly leaves two design choices open: the weights are "selected randomly" for demonstration, with the authors stating they "have to be determined experimentally" in a real deployment; and the paper validates the consumer side on 8 metered households, while its prosumer side uses one day of data from a simulated 13-bus smart-city network, augmented with a generative adversarial network (GAN) to 100 synthetic instances.

The second problem — whether a counterparty will honor a trade — is not addressed by [1]. Scoring it is only half of a solution: a platform that acts on a reliability signal, by refusing an offer or withholding settlement, also removes that offer's generation from the feeder. Whether that helps or harms the grid is an empirical question that, to our knowledge, prior reputation work does not test with a network model.

This paper makes five contributions, developed by first implementing [1]'s stated equations and empirically characterizing where they break:

1. We show, on metered consumer data and a public simulated prosumer benchmark, that the scheme's reputation score is **numerically unstable**: a reciprocal-deviation term in the prosumer score is unbounded near its own reference point, and no term in either score is bounded before being fed into threshold-based pricing logic that assumes a probability-like input. We quantify this precisely (Section VI-A).
2. We propose a **bounded reformulation** — a logistic squashing of every raw indicator, calibrated so benchmark behavior maps to 0.5 — under which the moving-average reputation is bounded in [0,1] *by construction* (a convexity argument), not by post-hoc clipping.
3. We test whether the scheme's arbitrary weights can be **learned against grid-stress targets that are not inputs to the score** — measured voltage sag, and power-flow voltage impact — under leave-one-participant-out evaluation and with rank-based as well as error-based metrics. The answer is informative rather than favorable: peak current is a valid signal of a household's own day-to-day grid stress but not of how households compare with each other, because voltage stress depends on network position. We then propose a **meter-estimated network-position term** — each household's Thevenin impedance, estimated from its voltage response to its own current steps, which defines [1]'s unspecified distance $d$ — and show that it reverses the between-household mis-ranking in every setting we tested, while reporting that eight households cannot establish this statistically and that location alone predicts voltage stress better than behavior (Section VI-B).
4. We propose a **trade-reliability reputation layer** — delivery accuracy, timeliness, cancellation rate, and dispute history — that has no equivalent in [1], addressing the market-trust problem the base scheme does not cover, kept as a second, separate score rather than blended into the grid-behavior reputation.
5. We build a **predictive reliability gate and an end-to-end evaluation of its consequences** — for buyers, through a settlement ledger, and for the grid, through AC power flow on a benchmark feeder — with settlement and physical dispatch kept structurally separate. On a synthetic seller population, we find that the gate's advantage over a persistence baseline is in ranking rather than accuracy, that its threshold sensitivity is invisible on hand-picked snapshots but present on most days, and that enforcing it worsens every grid metric it moves on a load-dominated feeder (Section VII).

Contributions 1-3 are evaluated on metered consumer data and on a public simulated prosumer dataset (Section V); contributions 4-5 have no real ground truth available and are evaluated on synthetic seller populations. We state which applies wherever results appear. The on-chain parts are implemented in Solidity and cross-validated against the Python reference implementation.

---

## II. Background and Related Work

Existing reputation schemes for smart-grid and EV-charging P2P markets are predominantly feedback- or rating-based: belief-propagation trust models [5], [6], subjective-logic frameworks incorporating belief/disbelief/uncertainty [7], and page-rank-style consensus on peer ratings [8]. These approaches are vulnerable to rating manipulation and collusion, and — as [1] argues — provide only a qualitative signal where future, renewable-heavy grids need quantitative, measurement-grounded trust. Rating-based schemes extended onto blockchain platforms include reputation-weighted consensus for energy blockchains [9], secure private-charging-pile sharing [10], and anonymized parking-service rating [11]. [1]'s multi-parameter approach — scoring consumers and prosumers from smart-meter measurements rather than peer ratings — is the direct basis for this work; its equations, datasets, and blockchain architecture are summarized in Section III.

Closest in spirit to [1] is RBT [13], a distributed reputation system for blockchain-based P2P energy trading that rates each node's behavior as seller, buyer, and consensus participant from transaction outcomes, and is [1]'s own primary comparison point: [1] plots its consumer reputation trends against RBT and states that the achievable range "is restricted between 0.5 (initial value) ± 0.1," without making explicit whether this range describes RBT or [1]'s own scheme. RBT scores transactional behavior, whereas [1] scores grid impact from meter measurements; neither models the delivery-commitment reliability construct proposed in Section IV-C.

None of the schemes surveyed in [1] (or found in our own search of P2P energy-trading datasets, Section V) model trade-level commitment behavior — delivery accuracy, timeliness, cancellation, or disputes — as a reputation input. The closest adjacent work is in general e-commerce and ride-sharing trust systems, which use related constructs (on-time delivery rate, cancellation rate) but not in an energy-trading or blockchain-verified context. *A fuller survey of this adjacent literature is identified as future work (Section XI); the related-work treatment here is scoped to the smart-grid reputation literature [1] itself engages with.*

---

## III. Base Model: Replication and Identified Limitations

### A. Equations

Consumer reputation combines inverse peak current and consumption deviation from a benchmark (Eq. 1 below, following [1]'s Eq. 3-5):

$$S_c = w_{c1} \cdot \frac{1}{I_p} + w_{c2} \cdot \frac{E_d - E_a}{E_d}, \qquad R_{c,t} = \alpha S_c + \beta R_{c,t-1}$$

Prosumer reputation combines a voltage-rise "momentum" deviation and the net export/import ratio (following [1]'s Eq. 6-9):

$$M_k = E_E \times d, \qquad S_p = w_{p1} \cdot \frac{1}{(M_k - \bar{M_k})/\bar{M_k}} + w_{p2} \cdot \frac{E_E - E_I}{E_I}, \qquad R_{p,t} = \alpha S_p + \beta R_{p,t-1}$$

Both reputations are normalized against the maximum score achieved in a transaction session and mapped through a 95%-threshold rule to a price discount/surcharge (consumer) or sell-price bonus/restriction (prosumer).

### B. Replication Methodology

We re-implement Eq. 1-10 of [1] as published (`src/reputation.py`; implementation choices for details [1] leaves unspecified are stated in Section IV-A), and validate against two public datasets chosen to match [1]'s own described data as closely as possible (full justification in Section V): the GECAD/ISEP "Private Home" power-quality logs (8 single-family Portuguese households, 5-minute sampling — an exact match to [1]'s stated consumer dataset) and a 13-bus distribution network dataset with 15 house-complex loads and 7 office buildings at 15-minute resolution [12] (the closest publicly available match to [1]'s "13-bus distribution network ... BISITE laboratory" description, which we could not locate as a public dataset).

### C. Identified Limitations

Running the literal equations on these datasets surfaces three concrete issues, not visible from the equations alone:

1. **Numerical instability.** The momentum-deviation term $1/((M_k-\bar{M_k})/\bar{M_k})$ is a reciprocal of a quantity that passes through zero whenever a prosumer's momentum equals the network average — a *good* outcome physically, but one that makes the term diverge. In simulation this produced raw scores swinging from -190 to +160; on the prosumer dataset, one bus reached $R_p \approx -25$, with a correspondingly negative "selling price" under the threshold-pricing rule.
2. **No boundedness guarantee.** Neither $S_c$ nor $S_p$ is constrained to any fixed range before the moving average is applied, so a consumer far over the consumption benchmark can drive reputation strongly negative — observed on 2 of the 8 metered households. The threshold-pricing logic (95% cutoff) implicitly assumes a probability-like input in $[0,1]$; nothing in the base scheme enforces this.
3. **Arbitrary weights.** $w_{c1}, w_{c2}, w_{p1}, w_{p2}$ are stated in [1] to be "selected randomly" for demonstration purposes, with the authors noting real deployment requires experimental determination — an open problem the base paper does not solve.

Section VI-A quantifies (1) and (2) directly: on these datasets, the base model's reputation value stays within the valid $[0,1]$ range only 66.4% of the time (consumer) and 25.7% of the time (prosumer).

---

## IV. Proposed Improvements

### A. Bounded Reformulation

Each raw indicator is passed through a logistic squashing function before being combined:

$$\text{squash}(x; k) = \frac{1}{1 + e^{-kx}}$$

calibrated so that benchmark/average behavior maps to 0.5, better-than-benchmark approaches 1, and worse-than-benchmark approaches 0 — matching the base scheme's own 0.5 initial-reputation seed. Concretely, the momentum term becomes $\text{squash}(-(M_k-\bar{M_k})/\bar{M_k})$: bounded, monotonic, and smooth through the zero-deviation point that broke the original reciprocal. Because every term is now in $[0,1]$ and the combination weights sum to 1, the weighted score $S$ is in $[0,1]$ by convexity; because the moving average $R_t = \alpha S + \beta R_{t-1}$ is itself a convex combination of two values in $[0,1]$, $R_t$ remains in $[0,1]$ for all $t$ — an inductive guarantee, not a runtime clip. Implementation: `src/reputation_v2.py`.

*Note on fidelity to [1]:* in the typeset Eq. 8 of [1], the momentum term is a fraction whose numerator is 1 and whose denominator is the nested fraction $(M_k-\bar{M_k})/\bar{M_k}$, set in reduced type, the same layout [1] uses for the $1/I_p$ term of its Eq. 3. We implement exactly this form, so the instability reported in Section III-C is a property of Eq. 8 as published. [1] leaves three details unspecified, and we state our choices: (i) the term is undefined when $M_k=\bar{M_k}$, and we assign it 0 in that case; (ii) the normalized momentum $M_{T,k}$ of [1]'s Eq. 7 is defined but does not appear in Eq. 8, so we follow Eq. 8 as printed and use the deviation of $M_k$ itself; (iii) the dataset of Section V has no line-length field, so the distance $d$ in $M_k=E_E\times d$ (Eq. 6 of [1]) is approximated by the bus's topological index.

### B. Weight Calibration and a Network-Position Term

[1] states that its weights were "selected randomly" and "have to be determined experimentally." We ask whether they can be learned from data. Because the two weights per domain sum to 1, fitting is a one-dimensional search (101-point grid) minimizing mean squared error (MSE) between the score and a target $1 - \text{normalized stress}$. Implementation: `src/weight_optimizer.py`.

*Targets.* A target built from the score's own inputs would make weight learning circular, so each grid-behavior score is fit against a quantity it does not see:

- **Consumer: measured voltage sag.** The household loggers record RMS voltage alongside current. For each household-day, the sag is the day's median RMS voltage minus the 1st percentile of the per-interval minimum RMS voltage (`src/data_loader.py`). Within every one of the 8 households, 5-minute voltage falls as the household's own current rises (correlation -0.16 to -0.45), so the sag carries the household's own contribution, alongside upstream conditions it does not control.
- **Prosumer: power-flow voltage impact.** The prosumer dataset contains no voltages or line impedances. We map its five house-complex buses onto the buses with the same index of the CIGRE MV benchmark feeder (pandapower), apply each bus's aggregate net injection from the dataset at every 15-minute interval, and solve an AC power flow with and without that bus's own injection. The difference in its own voltage is its self-induced voltage change. Per bus-day, the stress has two equally weighted, separately min-max-scaled components, the largest self-induced rise (export) and the largest self-induced sag (import), each divided by the bus's house count to give a per-household impact (`src/grid_voltage_impact.py`). This target uses the benchmark feeder's line impedances in place of the score's topological-index proxy for distance.

For comparison, we also fit against input-based stress proxies of the kind available when no independent measurement exists: squared exceedances of peak current and daily energy (consumer) and of momentum and import deficit (prosumer) beyond a mean-plus-one-standard-deviation threshold. These are reshapings of the score's own inputs and are reported only to show how much that choice changes the conclusion.

*Evaluation.* All results are reported under leave-one-group-out cross-validation: leave one household out (8 folds), leave one prosumer bus out (5 folds). In each fold, every data-derived quantity — thresholds, target scaling, and the weight itself — is fit on the remaining groups only; out-of-fold errors are pooled over all records. Because reputation is used to rank participants and apply a threshold, MSE alone is not sufficient: a weight can reduce MSE simply by moving the score's mean toward the target's. We therefore also report Spearman rank agreement between score and target, both pooled across participants (between-participant ranking) and averaged over each participant's own days (within-participant ranking). Learned-weight uncertainty is characterized by percentile bootstrap (500 resamples, refitting the target scaling and the weight per resample, `src/bootstrap.py`). Results: Section VI-B, Tables 2-3.

*Network-position term.* Section VI-B shows that a consumer score built from peak current ranks households against each other in the wrong order, because voltage stress depends on where a household is connected. [1]'s prosumer momentum term $M_k = E_E \times d$ is an attempt to include position, but [1] does not say how the distance $d$ is obtained. We propose that each meter estimate its own position from its own data. Between two consecutive 5-minute intervals, a step $\Delta I$ in the household's own current is met by a voltage change $\Delta V \approx -Z\,\Delta I$, where $Z$ is the Thevenin impedance seen from the connection point. We estimate
$$\hat{Z} = \operatorname{median}\left(-\Delta V / \Delta I\right)$$
over all steps with $|\Delta I| \ge 1$ A, per phase, pooling phases (a three-phase household's appliance steps fall on one phase at a time, so averaging currents across phases first would shrink every step threefold). First differences are essential: in levels, the evening peak lowers everyone's voltage while raising this household's current, so a level regression folds the neighbors' effect into $\hat{Z}$. The median makes the estimate robust to upstream voltage changes that happen to coincide with a step. The household's own peak voltage drop, $\hat{Z} \times I_p$, then replaces raw peak current in the bounded consumer score, entering through the same logistic squash around a reference value (the training population's mean drop), so the boundedness argument of Section IV-A is unchanged (`src/network_position.py`).

Because $\hat{Z}$ and the voltage-sag target both come from the household's voltage measurements, $\hat{Z}$ must never be estimated on a day it is scored on. Each household's days are therefore split in time: $\hat{Z}$ is estimated from the first half (calibration), and every score is evaluated on the second half only (60 household-days). Since evidence about ranking *between* households rests on only 8 households, whose days are not independent of each other, confidence intervals come from a household-cluster bootstrap (households resampled with replacement, 2,000 resamples). Results: Section VI-B, Table 4.

### C. Trade-Reliability Reputation Layer

We define a second, independent reputation dimension answering a question the base scheme does not address: will this specific counterparty honor a specific trade? Four indicators, each a ratio already bounded in $[0,1]$:

- **Delivery accuracy**: $1 - |delivered - promised| / \max(promised, \text{floor})$, computed as a ratio-of-sums over a trade window (total delivered / total promised), not a mean of per-trade ratios — averaging per-trade ratios lets a handful of small-denominator trades dominate the result, a standard instability avoided here by aggregating at the window level.
- **Timeliness**: a shortfall in a given hour counts as on-time if made up within a 1-hour grace period by surplus delivery; otherwise it is a miss.
- **Cancellation rate**: fraction of committed trades withdrawn before the delivery window.
- **Dispute rate**: auto-triggered on severe accuracy or timeliness failure, plus a small injected rate of independent disputes.

Combined via the same weighted-sum-plus-moving-average structure as the grid-behavior score (`src/trade_reliability.py`), with weights learned against a squared "buyer harm" index that weights confirmed failures (cancellation, dispute) more heavily than degree-of-quality shortfalls (accuracy, timeliness). No dataset records an independent trade outcome, so this index is a function of the same four indicators the score combines: the learned weights encode the harm index's stated priorities rather than an empirical finding, and are reported as such. Because all four raw indicators are already ratios in $[0,1]$, no squashing step is needed here; boundedness follows directly from the same convexity argument as Section IV-A.

Validation data comes from two sources (`src/trade_simulator.py`): (i) a fully synthetic archetype test (reliable / flaky / strategic-canceller sellers, with known, controlled behavioral parameters) used to confirm the score discriminates correctly under ground-truth-known conditions; and (ii) a simulation grounded in the 13-bus dataset's hourly export profiles, using leave-one-day-out climatology as the delivery forecast and the dataset's export as the delivered quantity. The dataset's day-to-day variation comes from a single PV profile shared by all buses (Section V), so this is an illustration of the construct on realistic export shapes, not a test against independent sellers.

### D. Blockchain Architecture

Two Solidity contracts (`blockchain/contracts/`). `TradeReliability.sol` is a full on-chain port of Section IV-C — a pure fixed-point integer computation (ratios and weighted sums only, no exponentials), hence an *exact* port rather than an approximation; it exposes the commit/deliver/cancel/dispute lifecycle as discrete transactions and a `commitWindowUpdate` function that computes the windowed score and applies the moving average on-chain. `GridReputation.sol` implements Section IV-A's weighted combination, moving average, and threshold pricing on-chain, but — since Solidity has no native exponential/logistic function and approximating one on-chain would cost disproportionate gas for a computation repeated every transaction — accepts the already-squashed $[0,1]$ indicators as input, computed off-chain by the smart meter or DApp. This mirrors [1]'s own stated architecture ("computations can be offloaded to edge devices"); the contract enforces `indicator <= SCALE` and `w1+w2 == SCALE` as on-chain invariants, so the same boundedness guarantee from Section IV-A holds here by `require()`, not merely by Python arithmetic discipline.

Both contracts are cross-validated against the Python reference implementation: fixtures generated from the actual Python functions (`blockchain/scripts/generate_fixtures.py`) are replayed against the deployed contracts, and the on-chain output is asserted to match within fixed-point rounding tolerance (`blockchain/test/*.test.js`). Deployment and testing use Hardhat's local network; a real-testnet (Sepolia) deployment — needed for a latency figure comparable to [1]'s own measurement — is identified as future work (Section XI), pending wallet/RPC credentials outside the scope of this repository.

*Access control.* An earlier version of both contracts permitted any address to call `submitScore` / `commitWindowUpdate` for any participant — unrestricted write access to reputation state, which would have let an attacker set their own reputation to the maximum or an opponent's to zero, directly undermining the tamper-resistance claim this layer exists to support. This was caught in a self-review pass, not by the test suite, since every existing test happened to call as the same trusted account. Both contracts now restrict these functions to a registered `oracle` address (`GridReputation.sol`) or to the seller themselves / the oracle (`TradeReliability.sol`, since the underlying per-trade data is already seller/buyer-gated and tamper-resistant; the remaining gap was *triggering* someone else's recalculation, not forging data), each covered by a dedicated regression test asserting the unauthorized call reverts.

### E. Predictive Reliability Gate and Grid-Impact Evaluation

The trade-reliability score of Section IV-C *describes* a completed window. A platform that wants to act on reliability — refuse an offer, or withhold settlement credit — needs a *forecast* of the next window, and acting has a physical consequence: refusing a seller's offer removes that generation from the feeder. This subsection defines a predictive gate and an evaluation pipeline that measures both consequences, for buyers (fulfillment) and for the grid (AC power flow). The base paper [1] contains neither component; they are an extension, not a correction.

*Gate.* Each seller-day window yields the four indicators of Section IV-C and a binary label fixed before any model was fit: a window is *good* if it has no cancellations and delivery accuracy is at least 0.9. Day $T$'s indicators are paired with day $T+1$'s label, and every split is time-ordered per seller, never row-random, because a seller's windows are serially dependent. The gate is a random forest (100 trees, depth 3) fit on five calibration seeds; its decision threshold is chosen on a separate, later threshold-selection fold by Youden's $J$, with ties broken toward the higher threshold, giving a single frozen threshold $\theta^* = 0.528$. The baseline is *persistence*: predict that tomorrow's label equals today's. (Section IV-C's weighted score is not used as the gate: as Section VII-A shows, it ranks windows well but is badly calibrated at a fixed cutoff.)

*Policies.* Each evaluated time slot is run under four conditions:

- **MSB** (matched-snapshot baseline): every seller's offer is injected; no gating.
- **Policy 0**: gating decisions are computed but not enforced — a control isolating the decision from its physical effect.
- **Policy 2**: gating enforced; a rejected seller's injection is curtailed to zero. *MSB vs. Policy 2 is the headline comparison.*
- **Policy 3**: Policy 2's physical dispatch, plus reassignment of a rejected seller's buyers, in the settlement ledger only, to accepted sellers' spare capacity.

Settlement and physics are kept structurally separate: a seller's physical injection is a function of its offered energy and the accept/reject decision only, never of settlement credit. Consequently Policy 3 cannot change any grid metric relative to Policy 2, and at 100% subscription it cannot change settlement either (accepted sellers have no spare capacity); both properties are checked on every evaluated slot rather than assumed. Settlement records enforce $\text{requested} = \text{credited} + \text{unmet}$ at construction, and fulfillment is a ratio of sums, $\sum \text{credited} / \sum \text{requested}$.

*Grid model.* The eight PV buses of the CIGRE MV benchmark feeder (pandapower) are the sellers; its 1.5 MW wind unit is excluded as roughly 150 times the smallest PV unit and not household-scale. Each AC power flow reports bus voltages, line and transformer loading, total losses, and a continuous voltage-violation magnitude
$$J_V = \sum_{\text{bus}} \Big[\max(0.95 - v,\,0)^2 + \max(v - 1.05,\,0)^2\Big],$$
which, unlike a violation count, responds to small changes near the band edge. The $\pm 5\%$ band is our stated assumption; the benchmark object specifies none. Notably, the unmodified benchmark already has 6 of its 15 buses below 0.95 p.u. at full nominal load ($v_{\min} = 0.947$; 44.74 MW load against 1.71 MW of distributed generation): it is a load-dominated feeder operating near its lower voltage limit.

*Evaluation population.* No dataset records real seller reliability behavior (Section V), so the gate is evaluated on a synthetic population. Each of the eight seller buses is assigned one of the three archetypes of Section IV-C (three reliable, three flaky, two strategic-canceller) and a 30-day trade trajectory from its own seed, disjoint from the calibration seeds. Offers are household-scale (2 kWh nominal per trade) over 13 daylight hours, giving $29 \times 13 = 377$ evaluable (day, hour) slots (day 0 has no prior window). Implementation: `src/reliability_gate.py`, `src/p2p_allocation.py`, `src/grid_dispatch.py`, `src/grid_simulation.py`; 648 acceptance checks across 8 test suites cover the ledger identities, the policy equivalences, determinism, and the separation between calibration and evaluation data.

---

## V. Datasets

**Consumer.** GECAD/ISEP "Private Home" power-quality logger exports (IEEE PES-ISS data-sets collection), 8 single-family households in Portugal, 5-minute sampling, 8-24 days per household depending on logging period. An exact match to [1]'s stated dataset description.

**Prosumer.** "Energy consumption and renewable generation data of 5 aggregators" [12]: a 13-bus medium-voltage network with 15 house-complex loads (each an aggregate of 56-117 individual houses, scaled to a representative single household via the dataset's own house-count field — see `src/data_loader.py`), 7 office buildings, a shopping mall, hospital, and fire station, with wind/PV generation and EV charging, at 15-minute resolution over 7 days. It is a constructed scenario model, not metered data: PV output is computed from irradiance and temperature series, wind output from a turbine power curve, and loads from per-type profiles, assembled into a dated 7-day horizon for energy-scheduling studies. [1] describes its own prosumer data as coming from "a 13-bus distribution network, of a simulated smart city in the BISITE laboratory in Salamanca, Spain," and that data is not publicly available. We use [12] as a documented substitute because it matches every quantitative detail [1] gives (13-bus topology, 15 house complexes, 7 office buildings, 15-minute sampling) and is, like [1]'s, simulated. Prosumer-side results in this paper are therefore results on a public simulated benchmark, as [1]'s are on a non-public one; they are not claims about metered prosumers.

These 15 house-complex load columns map onto only **5 distinct network buses** (three co-located house columns per bus: bus 7 ← Houses 1-3, bus 10 ← Houses 4-6, bus 11 ← Houses 7-9, bus 3 ← Houses 10-12, bus 8 ← Houses 13-15, confirmed directly from `src/data_loader.py`'s load-to-bus mapping). The "5 prosumer buses" reported in Sections VI-E and IX are exactly this complete set of 5 buses, not a further-reduced sample; the 7 office-building columns and other commercial loads (mall, hospital, fire station) occupy separate buses and are excluded from the house-complex analysis because their multi-MW scale would distort a household-level comparison.

Two consequences of this construction limit how much independent variation the dataset contains, and we state them because they bound every prosumer-side result. First, the PV generation series is identical at all five house buses at every timestamp, so buses differ only in load scale (and, in the power-flow target of Section IV-B, network position). Second, the house load profiles repeat almost exactly from Monday to Friday. Day-to-day variation on the prosumer side therefore comes from one shared PV curve. Like [1], which augmented a single simulated day with a GAN, we have far less independent prosumer data than the raw record count suggests: 35 bus-days, but effectively 5 load levels times one PV trajectory.

**Trade-reliability.** No public dataset records P2P energy-trading delivery/cancellation/dispute outcomes (confirmed by search; the closest candidate, a Mendeley "Smart Grid Blockchain Transaction Dataset," has transaction timestamps/amounts but no cancellation or dispute fields). Delivery accuracy is grounded in the export profiles of [12] via a climatology forecast; cancellation and dispute behavior have no real-world analogue and are simulated, as detailed in Section IV-C and acknowledged as a limitation in Section X.

**Predictive gate and grid impact.** For the same reason, the gate of Section IV-E is evaluated on a fully synthetic seller population (8 sellers, 3 archetypes, 30 days each) placed on the CIGRE MV benchmark feeder, not on the 13-bus dataset; the two prosumer settings are never pooled.

---

## VI. Experimental Results

All results below are recomputed from the raw data by three scripts: `experiments/unified_results_table.py` (Tables 1, 5-7; output `results/unified_results_table.md`), `experiments/heldout_weight_validation_experiment.py` (Tables 2-3; output `results/heldout_weight_validation.json`), and `experiments/network_position_experiment.py` (Table 4; output `results/network_position.json`). Nothing in this section is manually transcribed from an earlier run.

### A. Table 1 — Reputation Stability

| Model variant | Consumer % in [0,1] | Consumer range | Prosumer % in [0,1] | Prosumer range |
|---|---|---|---|---|
| Base paper (Eq. 1-10, fixed 0.5/0.5) | 66.4% | [-1.08, 1.00] | 25.7% | [-0.89, 1.00] |
| + Bounded terms (default 0.5/0.5) | 100.0% | [0.28, 0.63] | 100.0% | [0.26, 0.63] |
| + Bounded terms + learned weights | 100.0% | [0.46, 0.53] | 100.0% | [0.22, 0.67] |

The base model's departure from the valid range is not an edge case — it is the majority behavior on the prosumer side (74.3% of observations outside $[0,1]$). The bounded reformulation eliminates this unconditionally, independent of the weight values used. The third row uses the learned weights of Section VI-B ($w_{c1}=1.00$, $w_{p1}=0.60$); it confirms that boundedness holds under those weights too, and is not evidence that the learned weights are better (Section VI-B addresses that question and largely answers it in the negative).

### B. Weight Learning

**Table 2 — Learned weights vs. equal weights: in-sample and held-out MSE.** Reduction is relative to 0.5/0.5 (0.25 each for trade). Held-out: leave one household / bus / day out; "folds won" counts held-out groups on which the learned weight had lower MSE than equal weights.

| Domain | Target | Learned $w_1$ | In-sample reduction | Held-out MSE (equal → learned) | Held-out reduction | Folds won | $w_1$ across folds |
|---|---|---|---|---|---|---|---|
| Consumer | Measured voltage sag | 1.00 | 14.0% | 0.1154 → 0.1076 | 6.8% | 6/8 | [0.87, 1.00] |
| Consumer | Input-based proxy | 1.00 | 11.5% | 0.2517 → 0.2279 | 9.5% | 6/8 | [1.00, 1.00] |
| Prosumer | Power-flow voltage impact | 0.62 | 1.3% | 0.1342 → 0.1749 | **-30.3%** | 1/5 | [0.38, 0.97] |
| Prosumer | Input-based proxy | 0.60 | 0.6% | 0.2032 → 0.2653 | **-30.6%** | 2/5 | [0.31, 1.00] |
| Trade | Harm index (function of the score's inputs) | 4 weights | 54.2% | 0.0555 → 0.0286 | 48.4% | 6/7 | — |

**Table 3 — Rank agreement (Spearman) between score and measured stress target.** Higher is better (score high where stress is low). "Between" pools all records; "within" is the mean over participants of the correlation across that participant's own days, with the range across participants in brackets.

| Domain | Weights | Between participants | Within participants |
|---|---|---|---|
| Consumer | $w_{c1}=0$ (consumption only) | +0.10 | +0.05 [-0.31, +0.62] |
| Consumer | $w_{c1}=0.5$ (equal) | +0.06 | +0.05 [-0.27, +0.66] |
| Consumer | $w_{c1}=1$ (current only, learned) | **-0.40** | **+0.32** [+0.01, +0.57] |
| Prosumer | $w_{p1}=0$ (export ratio only) | -0.03 | -0.44 [-1.00, +0.68] |
| Prosumer | $w_{p1}=0.5$ (equal) | +0.13 | +0.41 [-0.02, +0.71] |
| Prosumer | $w_{p1}=0.62$ (learned) | +0.13 | +0.41 [-0.02, +0.71] |

*Consumers.* Every fit, in every fold and in 100% of bootstrap resamples, puts all or nearly all weight on peak current ($w_{c1}=1.00$, 90% CI [0.85, 1.00]), and that weight lowers held-out MSE (6.8%, 6 of 8 households). Table 3 shows what the MSE reduction does and does not mean. Within a household, current-weighting is a real improvement: on days a household draws more peak current, its voltage sags further, in all 8 households, and within-household rank agreement rises from +0.05 to +0.32. Between households, the same score ranks them in the *wrong* order (-0.40). The MSE nonetheless falls because the current-only score's mean (0.50) sits closer to the target's mean (0.61) than the equal-weight score's (0.47): the error reduction comes from level, not from ordering. The reversal has a physical explanation: the sag a household sees depends on its position in the network — the impedance between it and the transformer, and its neighbors' load — not only on its own draw. Household 4, for example, draws the least current of the single-phase homes yet experiences the largest sags. A reputation score built from a participant's own meter readings, whether the form of [1] or our bounded form, cannot observe network position, so it can reward the right behavior within a participant while mis-ranking participants against each other.

*Prosumers.* Learned prosumer weights do not generalize. On a held-out bus they are about 30% worse than equal weights under either target, and the learned value moves from 0.38 to 0.97 depending on which bus is held out. In-sample improvement is negligible (1.3%), and within-bus rank agreement is identical for the learned and equal weights (+0.41). The export-ratio term alone ranks a bus's days in the wrong direction (-0.44): it rewards export, which is exactly what produces voltage rise. Holding out a day rather than a bus gives a 0.7% reduction (6 of 7 days), consistent with the weight capturing little beyond the five buses' fixed load levels. Given the data structure described in Section V, we do not consider this sample sufficient to learn prosumer weights, and we retain equal weights.

*Input-based proxies.* The input-based proxies give the same qualitative picture as the independent targets — consumer weight 1.00, prosumer weights that fail to generalize — so the change of target does not drive the conclusion. Their in-sample reductions (11.5%, 0.6%) overstate held-out performance.

*Network position.* The impedance estimates range from 0.19 to 1.18 Ω across the eight households and are stable: estimated separately from the calibration and the evaluation period, they rank the households identically (Spearman +1.00). Household 4, whose low current and large sags drove the mis-ranking above, has the highest impedance (1.18 Ω): it is connected at a weak point of the network.

**Table 4 — Rank agreement (Spearman) with measured voltage sag on the evaluation period (60 household-days, second half of each household's days), with $\hat{Z}$ estimated from the first half only.** Brackets: 90% household-cluster bootstrap CI.

| Consumer score | Between households | Within households (mean) |
|---|---|---|
| Equal weights ($w_{c1}=0.5$) | +0.22 [-0.24, +0.54] | +0.18 |
| Peak current only ($w_{c1}=1$) | **-0.44** [-0.60, +0.22] | +0.26 |
| Consumption only ($w_{c1}=0$) | +0.26 [-0.20, +0.57] | +0.19 |
| Own voltage drop $\hat{Z} \times I_p$ only | **+0.34** [-0.32, +0.74] | +0.26 |
| Own voltage drop + consumption (0.5/0.5) | +0.27 [-0.23, +0.59] | +0.18 |
| *Diagnostic:* impedance $\hat{Z}$ alone (location, no behavior) | +0.77 [+0.17, +0.93] | — |

Replacing peak current with the household's own voltage drop reverses the between-household ranking from -0.44 to +0.34 while leaving within-household ranking unchanged (+0.26; $\hat{Z}$ is constant within a household, so it cannot affect the order of a household's own days). The reversal holds in all five robustness settings we ran — calibration on the first 30% or 50% of days, step thresholds of 0.5, 1 or 2 A — with the drop term between +0.19 and +0.36 and peak current between -0.38 and -0.44; the sixth setting (30% calibration, 2 A steps) yields too few steps to estimate $\hat{Z}$. We do not claim the improvement is statistically established. With eight households, the cluster-bootstrap interval for the drop term includes zero, and the drop term beats peak current in 88% of resamples (90% CI of the difference [-0.17, +1.22]). Under MSE, learned weights again do worse than equal weights on held-out households, for both the original score (-11.9%) and the network-position score (-4.0%), reinforcing that MSE is the wrong criterion for a ranking score.

The diagnostic row is the most consequential result in the table. Impedance alone, with no information about behavior, ranks households against voltage sag better (+0.77, interval excluding zero) than any score that includes behavior. Between households, the voltage stress a household experiences is mostly a matter of *where* it is connected, not *what* it draws. This creates a design choice that measurement-based reputation schemes, including [1]'s, have not confronted. A term like $\hat{Z} \times I_p$ correctly says that the same appliance does more harm at a weak point of the network; but a score that uses it to set prices partly charges households for their location, which they did not choose and cannot easily change. We see two defensible positions: keep reputation behavior-only and treat network position as the grid operator's concern — a location-dependent tariff or hosting-capacity limit, where it is already conventional — or include $\hat{Z}$ and state openly that reputation then mixes conduct with circumstance. Either way, $\hat{Z}$ gives [1]'s unspecified distance $d$ a concrete, measurable definition, and the same estimator applies to prosumers ($M_k = E_E \times \hat{Z}$) wherever voltage is metered; our prosumer dataset has no voltage measurements, so we cannot test that here.

*Trade reliability.* The harm-index target is a function of the trade score's own indicators, so the 48.4% held-out reduction shows that the learned weights reproduce the harm index's stated priorities on unseen days; it is not evidence that they predict buyer harm. Learned weights: accuracy/timeliness/cancellation/dispute = 0.41/0.49/0.09/0.00.

The three domains are three separate scores ($R_c$, $R_p$, and the trade-reliability score of Section IV-C are never combined); a result in one row is not evidence about another.

### C. Table 5 — Trade-Reliability Discrimination Power

| Weight scheme | reliable $R$ | flaky $R$ | strategic-canceller $R$ | separation margin |
|---|---|---|---|---|
| Equal weights (0.25 each) | 0.885 | 0.668 | 0.725 | 0.217 |
| Learned weights | 0.878 | 0.627 | 0.706 | 0.251 |

The learned trade weights widen the reliable-flaky separation margin from 0.217 to 0.251 on a single 30-day simulation of each archetype. Because the archetypes are generated by our own simulator and the weights encode our own harm index, this shows that the construct behaves as designed, not that it generalizes; no confidence interval is attached to this single run.

### D. Table 6 — Blockchain Cross-Validation and Gas Cost

18/18 Hardhat tests pass (16 original + 2 access-control regression tests added after the fix described in Section IV-D), including 10 cross-validation cases asserting Solidity output matches the Python reference within fixed-point rounding tolerance (±2 of a 1,000,000-unit scale). Gas cost over 100 transaction instances (local network; gas is network-independent and deterministic, unlike latency — see Section X; scaling behavior with window size is characterized separately in Section VIII-B):

| Transaction | mean gas | min | max |
|---|---|---|---|
| `commitTrade` | 129,301 | 129,147 | 143,447 |
| `confirmDelivery` | 72,496 | 72,484 | 72,496 |
| `commitWindowUpdate` (reputation calc.) | 41,838 | 40,937 | 80,672 |
| `submitScore` (reputation calc.) | 37,540 | 37,159 | 74,118 |

The high-outlier maxima on the reputation-calculation rows are explained, not noise: the first call for a given address pays Ethereum's cold-storage zero-to-nonzero `SSTORE` surcharge; subsequent calls for the same address cluster tightly around the steady-state mean.

### E. Table 7 — Trade-Reliability Construct Validation

Unlike Table 1, no base-paper equivalent exists to compare against here — the evidence is instead whether the construct behaves correctly under controlled, known-ground-truth conditions.

*Functional correctness:* under learned weights, the archetype ordering reliable (0.878) > strategic-canceller (0.706) > flaky (0.627) is correctly reproduced. The strategic-canceller archetype — good per-trade accuracy, but cancelling defensively in 25% of commitments — is correctly ranked below the genuinely reliable archetype, demonstrating the cancellation-rate term defeats a gaming strategy an accuracy-only metric would miss.

*Per-weight robustness* (300 bootstrap resamples, $n=14$ seller-day records, win rate vs. equal-weight baseline = 100%; as noted in Section VI-B, the target these weights are fit to is a function of the four indicators themselves):

| Weight | Point | 90% CI | Verdict |
|---|---|---|---|
| `w_accuracy` | 0.335 | [0.173, 0.694] | interchangeable at this $n$ |
| `w_timeliness` | 0.539 | [0.177, 0.716] | interchangeable at this $n$ |
| `w_cancellation` | 0.112 | [0.015, 0.216] | directionally solid |
| `w_dispute` | 0.014 | [0.000, 0.019] | robust (tight CI) |

The near-zero, tightly-bounded weight on dispute has a mechanistic explanation, not only a statistical one: disputes are auto-triggered from accuracy/timeliness failures in our simulator, so the dispute signal is largely redundant with information the other two terms already carry — a design observation as much as a statistical result.

*Dataset-grounded summary:* 2 of 5 house-complex buses had sufficient trade volume to evaluate (14 seller-day windows). Because all buses share one PV profile (Section V), which buses qualify is determined by their load level: the other 3 have loads large enough that they rarely or never export, and were excluded as a data-sufficiency decision. Mean per-day-window delivery accuracy 0.26 (whole-week aggregate accuracy for these same buses: 0.73 and 0.91 respectively — the two figures answer different questions, daily noise versus weekly total, and both are reported for transparency).

---

## VII. Reliability-Gated Trading and Its Grid Impact

This section evaluates the gate and pipeline of Section IV-E. Every result is on the synthetic population and the CIGRE MV benchmark feeder described there; none is a claim about real sellers or a real network. Sources: `RESULTS_PHASE_A_B.md` (Table 8, top two blocks), `results/stage2_gate_benchmark.json` (Table 8, bottom block), `results/stage4c_primary_comparison.json` and `results/stage4d_subscription_sensitivity.json` (Table 9), `results/stage4e_threshold_sweep.json` and `results/stage4f_population_scan.json` (Section VII-C, Table 10).

### A. Predictive Performance

**Table 8 — Next-window reliability prediction vs. persistence.**

| Evaluation | Model | Accuracy | AUC |
|---|---|---|---|
| Single seed, within-trajectory holdout (27 test transitions) | Random forest | 0.815 | 0.821 |
| | Logistic regression | 0.852 | 0.870 |
| | Persistence | 0.815 | 0.685 |
| | Weighted score (Section IV-C), equal / learned weights, 0.5 cutoff | 0.185 / 0.259 | 0.859 / 0.859 |
| 5 seeds, within-trajectory holdout (accuracy, mean ± s.d.) | Random forest | 0.852 ± 0.041 | — |
| | Logistic regression | 0.815 ± 0.107 | — |
| | Persistence | 0.867 ± 0.030 | — |
| Frozen calibrated gate, held-out seeds (232 transitions) | Random forest gate, $\theta^*=0.528$ | 0.888 | 0.929 |
| | Persistence | 0.879 | 0.865 |

The gate's advantage over persistence is in ranking, not in accuracy. Its AUC exceeds persistence's in both evaluations that report one (0.821 vs. 0.685; 0.929 vs. 0.865). Its accuracy ties persistence on the single seed, trails it across five seeds, and leads it by under one point on held-out seeds. The two protocols differ — a model refit per seed with a fixed 0.5 cutoff and a within-trajectory holdout, versus one model and calibrated threshold frozen before being applied to seeds never used in fitting — so their accuracy figures should not be pooled. The held-out evaluation's 232 transitions come from only 8 seller processes drawn from 3 archetypes, and no confidence interval is computed for it.

Table 8 also explains why the gate does not reuse the descriptive score of Section IV-C: that score ranks next-day outcomes about as well as the classifiers (AUC 0.859) but, thresholded at 0.5, its accuracy is 0.19-0.26, because the score sits at or above 0.5 for most windows while only 14.8% of test windows are good. A descriptive score and a decision rule need different calibration, which is why the gate's threshold is chosen from the ROC curve.

### B. Fulfillment and Subscription

**Table 9 — Buyer fulfillment (ratio of sums) at the frozen threshold, on the two extreme-energy slots of the population.**

| Slot | MSB / Policy 0 | Policy 2, 100% subscribed | Policy 3, 100% subscribed | Policy 2, 50% subscribed | Policy 3, 50% subscribed |
|---|---|---|---|---|---|
| Maximum offered energy | 1.000 | 0.399 (9.33 kWh unmet) | 0.399 | 0.399 | 0.797 (3.09 kWh reassigned) |
| Minimum nonzero offered energy | 1.000 | 0.465 (4.42 kWh unmet) | 0.465 | 0.465 | 0.931 (1.92 kWh reassigned) |

Enforcing the gate leaves 53-60% of requested energy unmet on these slots, because it rejects five of the eight sellers (all non-reliable archetypes). At full subscription Policy 3 is identical to Policy 2, as Section IV-E requires: there is no spare capacity to reassign into. At 50% subscription, reassignment doubles fulfillment while every grid metric of Policy 2 remains bit-identical to the 100% case, confirming that the settlement layer cannot leak into the physical one. Subscription sensitivity was tested on these two slots only.

### C. Threshold Sensitivity

On the two slots of Table 9, the five thresholds $\{0.3, 0.4, 0.5, 0.6, 0.7\}$ all produce the same decisions: gate scores split cleanly into accepted reliable sellers (0.75-0.82) and rejected others (0.001-0.07). Scanning all 377 slots reverses that impression: 247 slots (65.5%) are threshold-discriminating, in that threshold 0.3 and threshold 0.7 accept different sets of sellers. Because the gate scores a seller from its previous day's window, a seller's score is constant across the 13 hours of a day, so these 247 slots are 19 discriminating days out of 29, each repeated 13 times — not 247 independent observations. On day 1, hour 6, for example, the frozen threshold accepts buses {3, 6, 10} and threshold 0.7 accepts only {3, 10}; fulfillment falls from 0.440 to 0.284. The methodological point is general: a robustness conclusion drawn from a few hand-picked snapshots was overturned by scanning the full population, without any change to the model.

### D. Grid Impact

**Table 10 — Policy 2 minus MSB, all 377 slots, frozen threshold.** Signs count slots; every metric is one-signed across all 377 slots.

| Metric | Slots negative / zero / positive | Mean change |
|---|---|---|
| Minimum bus voltage (p.u.) | 377 / 0 / 0 | $-9.0 \times 10^{-5}$ |
| Mean bus voltage (p.u.) | 377 / 0 / 0 | $-5.4 \times 10^{-5}$ |
| Maximum bus voltage (p.u.) | 0 / 377 / 0 | 0 |
| Voltage-violation magnitude $J_V$ | 0 / 0 / 377 | $+5.3 \times 10^{-6}$ |
| Total losses (MW) | 0 / 0 / 377 | $+4.5 \times 10^{-4}$ |
| Maximum line loading (%) | 0 / 0 / 377 | $+0.13$ |
| Maximum transformer loading (%) | 0 / 0 / 377 | $+0.03$ |

On this feeder, enforcing reliability gating makes the grid slightly *worse* in every slot: removing rejected sellers' generation lowers voltages on an already under-voltage feeder, raises the violation magnitude, and raises losses and loadings, because that generation was offsetting local load. The effect is small — household-scale offers against a 44.7 MW feeder — and its direction is what removing any small distributed generator from a load-dominated feeder would produce; it is not specific to reliability. The finding is nonetheless the opposite of an assumption the literature tends to make implicitly: that a reliability or reputation filter is good for the grid as well as for buyers. Here, the filter protects buyers from unreliable counterparties at a physical cost the grid pays, and a platform choosing a threshold is choosing a point on that trade-off. The 377 slots span 29 days from 8 seller processes on one feeder; we compute no confidence interval, and we do not claim the direction would hold on a generation-dominated feeder, where curtailment would instead relieve over-voltage.

---

## VIII. Performance Analysis

Beyond whether the model is *correct* (Section VI), this section evaluates its computational and on-chain performance; Section IX then draws on these results, together with Section VI's, to position the model against the base paper and its own baseline.

### A. Computational Performance

Weight calibration (Section IV-B) is a one-dimensional (consumer/prosumer) or 4-simplex (trade-reliability) search, intentionally kept simple rather than requiring a heavier optimizer. Measured on a single commodity machine (single-threaded Python/NumPy, no GPU), a single point-estimate run completes in well under a tenth of a second for every domain: 0.027 s (consumer, 101-point grid, $n=116$), 0.009 s (prosumer, 101-point grid, $n=35$), 0.005 s (trade-reliability, 5,000-sample Dirichlet search, $n=14$). The bootstrap robustness characterization (Section IV-B, VI-B/E), which re-runs the full pipeline hundreds of times, is correspondingly the dominant computational cost but still modest in absolute terms: 8.881 s (consumer, 500 resamples), 2.432 s (prosumer, 500 resamples), 0.217 s (trade-reliability, 300 resamples) — 11.53 s total. The power-flow target of Section IV-B is the most expensive step in the paper, at about 4,000 AC power flows (roughly four minutes on the same machine); it is an offline evaluation cost, not part of the reputation computation itself. By contrast, parsing the raw Excel-format smart-meter exports used in this replication took 106 s — more than nine times longer than all weight optimization and bootstrap computation combined. This is a property of the legacy logger file format used by the datasets (Section V), not of the proposed algorithm; a production deployment reading from live meters or a database would not incur this cost, and it is reported here for completeness rather than as a criticism of the method.

### B. Blockchain Gas Cost and Scalability

Table 6 (Section VI-D) reports steady-state gas cost for each transaction type. For `commitWindowUpdate` — the transaction whose cost scales with usage, since `_windowScore` loops once over the trade window — we additionally measured gas as a function of window size directly, rather than only asserting linear scaling from the Solidity source. Six window sizes (1, 5, 10, 20, 50, 100 trades), each with a freshly-initialized seller to isolate the window-size effect from the one-time cold-storage initialization cost documented in Section VI-D, gave:

**Table 11 — `commitWindowUpdate` gas cost vs. trade-window size.**

| Window size | 1 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| Gas used | 80,672 | 109,048 | 144,530 | 215,470 | 428,290 | 782,990 |

A linear fit, $\text{gas} \approx 73{,}583 + 7{,}094 \times \text{window size}$, matches every measured point essentially exactly (each successive pair of points implies a marginal cost within 3 gas of 7,094.1 per additional trade, i.e. $R^2 \approx 1.000$), confirming the theoretical $O(n)$ prediction from the contract's single loop with direct measurement rather than static-code inference alone. In practical terms: a seller with a 100-trade settlement window pays roughly 10x the gas of a 1-trade window, not substantially more — the per-trade marginal cost is small and predictable, which is favorable for scalability to realistic trading volumes.

### C. Convergence Speed of the Moving-Average Reputation

Eq. 2's update rule, $R_t = \alpha S + \beta R_{t-1}$, is a geometric recurrence: for a persistently constant session score $S$, $|R_t - S| = \beta^t |R_0 - S|$. Since both $R_0$ and $S$ are bounded in $[0,1]$ (Section IV-A), $|R_0 - S| \le 1$ in the worst case, so the number of sessions required to bring reputation within a tolerance $\varepsilon$ of its steady-state value is bounded by $t \ge \log(\varepsilon)/\log(\beta)$. At the default $\alpha=\beta=0.5$ used throughout this paper, reaching within $\varepsilon=0.01$ of steady state requires at most $\lceil \log(0.01)/\log(0.5) \rceil = 7$ sessions, regardless of how far the initial 0.5 seed is from a participant's true long-run behavior — an analytical guarantee, not an empirical observation, and one that holds for the bounded reformulation specifically because both $S$ and $R_{t-1}$ are confined to $[0,1]$ rather than potentially unbounded as in the base scheme (Section III-C).

---

## IX. Comparative Analysis

Section VI compares the proposed model against the base paper's own equations on identical data, and Section VIII measures its computational/on-chain performance in isolation (within-study results). This section instead situates the proposed model against the base paper [1] and its own primary comparison baseline, RBT [13], as a feature- and behavior-level comparison. RBT's row below reflects what [1] itself reports about RBT (we did not independently re-implement RBT; its own source code/weights were not available to us), stated as such rather than implied to be independently verified.

**Table 12 — Comparative analysis against the base paper and its own baseline.**

| Aspect | RBT [13] (as reported in [1]) | Base paper [1], as replicated | Proposed model |
|---|---|---|---|
| Reputation basis | Transaction-outcome ratios per role (seller/buyer/consensus node) | Smart-meter measurements (peak current, momentum) | Smart-meter measurements (same base signals) + independent trade-reliability layer |
| Score boundedness | Not stated; [1] reports a range of 0.5 ± 0.1 in a comparison plot against RBT without making explicit which scheme it describes | Not guaranteed; measured 66.4% (consumer, metered) / 25.7% (prosumer, simulated benchmark) in-range (Table 1) | $[0,1]$ by construction (Section IV-A), measured 100.0% in-range (Table 1) |
| Weight determination | Not specified in [1]'s description | Arbitrary, stated as "selected randomly" [1] | Tested against measured and power-flow voltage targets under held-out evaluation (Tables 2-3): consumer peak-current weighting helps within a participant but mis-ranks participants; a meter-estimated impedance term reverses the mis-ranking (Table 4, not statistically established at n = 8); prosumer weights do not generalize, so equal weights are retained |
| Trade-level reliability (delivery accuracy, timeliness, cancellation, disputes) | Partial — rates success/failure ratio per role, not these four specific dimensions | Not modeled | Dedicated four-metric construct (Section IV-C), shown to behave as designed on simulated archetypes (Table 5, Table 7); no real trade outcomes available |
| On-chain execution | Yes (blockchain-based, per [1]'s description) | Yes (Ethereum Sepolia, Solidity/Remix) | Yes (Hardhat-tested Solidity, access-controlled — Section IV-D) |
| Validation data | Not detailed in [1]'s description | 8 metered consumer households; prosumer side: 1 day from a simulated smart-city network (not public), GAN-augmented to 100 instances | 8 metered consumer households; prosumer side: 7 days of a public simulated scenario dataset, no augmentation, one PV profile shared by all buses (Section V) |
| Statistical characterization of reported values | Not reported | Not reported (point values only) | Leave-one-participant-out evaluation, rank agreement, and bootstrap 90% CIs for learned weights (Tables 2, 3, 7) |
| Blockchain cost reporting | Not reported | Reported (Sepolia; Table 3 values not extractable from the source PDF for direct numeric comparison) | Reported: 100-instance gas benchmark (Table 6) plus a measured gas-vs-window-size scaling law (Section VIII-B, Table 11) |
| Acting on reliability (gating, settlement, grid effect) | Not described in [1]'s account of RBT | Reputation sets price only; grid effect not evaluated | Predictive gate with calibrated threshold; settlement ledger and AC power flow on a benchmark feeder; synthetic population (Section VII) |

The comparison is deliberately asymmetric in evidentiary weight: every claim in the "Proposed model" column is backed by a table or figure elsewhere in this paper; the RBT column is a secondary report of what [1] states about RBT, not an independent replication, and is presented as such.

---

## X. Discussion and Limitations

**Network position.** The central negative finding of Section VI-B is structural, not statistical: voltage stress at a connection point depends on the impedance between that point and the transformer and on neighbors' behavior, neither of which appears in a score computed from a participant's own consumption or export. The meter-estimated impedance term addresses the first of these, but its evidence is limited in three ways. It rests on eight households, too few for the cluster-bootstrap interval to exclude zero. $\hat{Z}$ and the voltage-sag target are measured at the same connection point; the temporal split prevents $\hat{Z}$ from being estimated on a scored day, but not from sharing that point's physics with the target. And the estimator has been tested on consumers only, since our prosumer dataset has no voltage measurements. Finally, because location alone predicts voltage stress better than behavior, whether $\hat{Z}$ belongs in a participant's reputation at all — rather than in a location-dependent tariff — is a design and fairness choice, not a question the data can settle.

**Sample size and data structure.** 8 consumer households (116 household-days) and 5 prosumer buses over 7 days are small samples, and the prosumer data has less independent variation than its record count suggests: one PV profile shared by all buses and weekday-repeating loads (Section V). We therefore report every weight-learning result held-out by participant, and treat the failure of prosumer weights to generalize as a finding about this data rather than evidence that prosumer weights cannot be learned with more and better data.

**Weight-learning targets.** The consumer target (measured voltage sag) also reflects upstream conditions the household does not control; the within-household voltage-current correlation (-0.16 to -0.45) shows the household's own contribution is present but partial. The prosumer target is computed, not measured: it depends on mapping the dataset's buses onto the CIGRE MV benchmark buses with the same index, on CIGRE's published loads as background, and on a linear per-household division of each cluster's voltage impact. The trade-reliability target is a function of the score's own indicators; no independent trade outcome exists in any dataset we found.

**Trade-reliability ground truth.** Delivery accuracy is grounded in the dataset's export profiles; cancellation and dispute behavior have no real-world analogue in any dataset we could find and remain simulated, with documented, labeled parameters (Section IV-C, V). The construct has been validated against its own design intent (Tables 5 and 7) but not against an alternative formulation or real trading-platform logs.

**Gate and grid-impact scope.** Every result in Section VII comes from 8 seller processes drawn from 3 archetypes on one benchmark feeder. The 377 evaluated slots collapse to 29 distinct day-level gate decisions, and day-to-day independence is not established (a lag-1 autocorrelation check found one of eight sellers borderline significant), so no confidence interval is computed on these statistics. Offers are household-scale (2 kWh) on a 44.7 MW feeder, so the grid effects are small by construction; the $\pm 5\%$ voltage band is an assumed criterion; and the direction of the grid effect is expected to reverse on a generation-dominated feeder. Settlement records establish what was credited, not that a particular seller's energy physically reached a particular buyer.

**Blockchain latency.** Gas cost (Table 6) is network-independent and directly reportable; latency is not — local-network mining is near-instantaneous and not comparable to the ~15 s Sepolia block time [1] cites, or to the latencies [1] reports for its Sepolia deployment. A real-testnet deployment is required for an honest latency comparison and has been deliberately deferred pending wallet/RPC credentials.

**Related work.** This paper's related-work treatment (Section II) is scoped to the literature [1] itself engages with; a broader survey of general (non-energy) trust and reliability scoring systems, and a search for any newer P2P energy-trading reputation work published after [1], has not yet been conducted.

---

## XI. Conclusion and Future Work

We implement a recent blockchain-based, multi-parameter P2P energy-trading reputation scheme [1] as published and show that its score leaves the valid range a third of the time on metered consumer data and most of the time on a public simulated prosumer benchmark. A bounded reformulation removes this failure by construction. Testing whether the scheme's arbitrary weights can be learned, against grid-stress targets the score does not use and under held-out evaluation, gives a qualified answer: consumer peak current is a valid signal of a household's own day-to-day grid stress, but ranks households against each other in the wrong order because voltage stress depends on network position; prosumer weights do not generalize on the available data. A network-position term that each meter estimates for itself — its Thevenin impedance, from its voltage response to its own current steps — gives [1]'s unspecified distance a measurable definition and reverses the mis-ranking in every setting we tested, although eight households cannot establish this statistically, and location alone predicts voltage stress better than behavior. We also propose a trade-reliability score absent from the base scheme and a predictive gate that acts on it. In simulation on a benchmark feeder, the gate out-ranks persistence without clearly beating its accuracy, its threshold matters on most days although hand-picked snapshots suggested otherwise, and enforcing it costs the grid voltage and losses because the rejected offers were offsetting load: reliability filtering protects buyers at a physical cost the platform should weigh when choosing a threshold. Both reputation scores are implemented as cross-validated Solidity smart contracts.

Future work, in order of what the results above most need: (i) the network-position term on more households, enough for between-household evidence to be statistically decisive, and on metered prosumers, where it defines the momentum term as $M_k = E_E \times \hat{Z}$; (ii) a longer prosumer dataset with per-bus PV and measured voltages, to test prosumer weights properly; (iii) a reputation-and-tariff design that resolves the fairness question of Section VI-B, deciding which part of network stress a participant should answer for; (iv) real P2P trading records with cancellation and dispute outcomes, to validate the trade-reliability score and the gate against observed seller behavior; (v) the gate on a generation-dominated feeder and at realistic PV penetration, where curtailment should relieve over-voltage rather than deepen under-voltage, and a threshold-selection rule that prices the grid cost alongside buyer protection; (vi) a Sepolia testnet deployment for a latency comparison matching [1]'s methodology; (vii) a broader related-work survey; and (viii) an independent re-implementation of RBT [13] on these datasets.

---

## References

[1] C. Yapa, C. de Alwis, U. Wijewardhana, M. Liyanage, and J. Ekanayake, "Empowering P2P Energy Networks: A Blockchain-Based Multi-Parameter Reputation Management System for Grid Enhancement," *IEEE Open Access J. Power Energy*, vol. 12, pp. 614-624, 2025, doi: 10.1109/OAJPE.2025.3603938.

[2] M. B. Mollah et al., "Blockchain for future smart grid: A comprehensive survey," *IEEE Internet Things J.*, vol. 8, no. 1, pp. 18-43, Jan. 2021.

[3] M. Andoni et al., "Blockchain technology in the energy sector: A systematic review of challenges and opportunities," *Renew. Sustain. Energy Rev.*, vol. 100, pp. 143-174, Feb. 2019.

[4] D. Almeida, S. Abeysinghe, M. P. Ekanayake, R. I. Godaliyadda, J. Ekanayake, and J. Pasupuleti, "Generalized approach to assess and characterise the impact of solar PV on LV networks," *Int. J. Electr. Power Energy Syst.*, vol. 121, Oct. 2020, Art. no. 106058.

[5] E. Ayday and F. Fekri, "Iterative trust and reputation management using belief propagation," *IEEE Trans. Depend. Secure Comput.*, vol. 9, no. 3, pp. 375-386, May 2012.

[6] E. Ayday, H. Lee, and F. Fekri, "An iterative algorithm for trust and reputation management," in *Proc. IEEE Int. Symp. Inf. Theory*, Jun. 2009, pp. 2051-2055.

[7] X. Huang, R. Yu, J. Kang, and Y. Zhang, "Distributed reputation management for secure and efficient vehicular edge computing and networks," *IEEE Access*, vol. 5, pp. 25408-25420, 2017.

[8] O. Samuel and N. Javaid, "GarliChain: A privacy preserving system for smart grid consumers using blockchain," *Int. J. Energy Res.*, vol. 46, no. 15, pp. 21643-21659, Dec. 2022.

[9] Y. Wang, Z. Su, and N. Zhang, "BSIS: Blockchain-based secure incentive scheme for energy delivery in vehicular energy network," *IEEE Trans. Ind. Informat.*, vol. 15, no. 6, pp. 3620-3631, Jun. 2019.

[10] Y. Wang et al., "Blockchain-based secure and cooperative private charging pile sharing services for vehicular networks," *IEEE Trans. Veh. Technol.*, vol. 71, no. 2, pp. 1857-1874, Feb. 2022.

[11] M. M. Badr et al., "Smart parking system with privacy preservation and reputation management using blockchain," *IEEE Access*, vol. 8, pp. 150823-150843, 2020.

[12] Almeida et al., "Evolutionary Algorithms for Energy Scheduling under uncertainty considering Multiple Aggregators," in *Proc. 2021 IEEE Congr. Evol. Comput. (CEC)*, 2021, pp. 225-232, doi: 10.1109/CEC45853.2021.9504942. Dataset: Zenodo record 4399670. (Note: full author list/first initial not independently confirmed beyond this citation string — verify against the published CEC proceedings before final submission. This is a GECAD/Polytechnic of Porto group publication, distinct from the Almeida co-authoring ref. [4], a Sri Lanka/Cardiff-affiliated group.)

[13] T. Wang, J. Guo, S. Ai, and J. Cao, "RBT: A distributed reputation system for blockchain-based peer-to-peer energy trading with fairness consideration," *Appl. Energy*, vol. 295, Aug. 2021, Art. no. 117056.

---

*Compiled from: `src/reputation.py`, `src/reputation_v2.py`, `src/weight_optimizer.py`, `src/bootstrap.py`, `src/trade_reliability.py`, `src/trade_simulator.py`, `src/cost_model.py`, `src/data_loader.py`, `src/grid_voltage_impact.py`, `src/reliability_prediction.py`, `src/reliability_gate.py`, `src/p2p_allocation.py`, `src/grid_dispatch.py`, `src/grid_simulation.py`, `src/snapshot_selection.py`, `blockchain/contracts/*.sol`, `blockchain/scripts/measureGas.js`, `blockchain/scripts/measureGasScaling.js`, `experiments/*.py` (including `measure_timing.py`). Full project documentation: `README.md`.*
