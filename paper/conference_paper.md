# Bounded and Trade-Aware Reputation Management for Peer-to-Peer Energy Trading

**Document type:** Conference paper (condensed, ~6-page IEEE conference conventions, two-column). For the full-length treatment with extended discussion, dataset justification, and per-weight robustness breakdowns, see `journal_paper.md`.

**Status:** working draft, content-complete, not yet in a specific venue's LaTeX template.

---

## Abstract

A recent multi-parameter, blockchain-executed reputation scheme for peer-to-peer (P2P) energy trading [1] scores consumers and prosumers directly from smart-meter telemetry rather than subjective peer ratings. We implement the base paper's equations as published and evaluate them on two public datasets: metered data from eight households matching the base paper's described consumer data, and a simulated 13-bus scenario dataset substituting for the base paper's own simulated, non-public prosumer data. We find its reputation score is valid (within [0,1]) only 66.4% of the time for consumers and 25.7% for prosumers — the rest of the time it takes values the scheme's threshold-based pricing cannot interpret (observed ranges -1.08 to 1.00, -0.89 to 1.00). A bounded reformulation is in [0,1] by construction and stays valid 100% of the time on the same data. We then test whether the scheme's arbitrary weights can be learned, against grid-stress targets the score does not use (measured voltage sag; power-flow voltage impact), under leave-one-participant-out evaluation. Consumer peak current improves within-household ranking of voltage stress (Spearman 0.05 to 0.32) but ranks households against each other in the wrong order (-0.40), because voltage stress depends on network position; prosumer weights do not generalize to unseen buses. Defining [1]'s unspecified distance term as a network impedance each meter estimates from its own voltage response reverses the between-household mis-ranking (-0.44 to +0.34 on unseen days), though eight households cannot establish this statistically, and impedance alone predicts voltage stress better than behavior, which raises a fairness question for reputation-based pricing. We additionally propose a trade-level reliability score (delivery accuracy, timeliness, cancellation, disputes), absent from the base scheme, that separates seller archetypes under simulation; cancellation and dispute behavior remain simulated. Both scores are implemented as access-controlled Solidity smart contracts, cross-validated against the Python reference implementation (18/18 tests passing), with measured gas cost over 100 transaction instances.

**Index Terms —** Blockchain, multi-factor reputation, peer-to-peer energy trading, smart grid 2.0, trade reliability.

---

## I. Introduction

Smart Grid 2.0 lets consumers and prosumers trade energy directly [2]. This raises two distinct trust problems: uncoordinated participant behavior degrades grid stability and needs a reputation mechanism to discourage it [3]; separately, a P2P market is still a market, and a seller can promise energy, deliver less, deliver late, or cancel, with no mechanism today for buyers to identify reliable counterparties.

Yapa et al. [1] address the first problem with a multi-parameter scheme computing consumer/prosumer reputation from peak current, consumption deviation, voltage-rise "momentum," and net export, executed by smart contracts for transparency. The scheme's weights are explicitly "selected randomly" for demonstration, and its prosumer-side validation uses one day from a simulated smart-city network, augmented with a GAN.

**Contributions:** (i) we show, on metered consumer data and a public simulated prosumer benchmark, that [1]'s literal equations produce an out-of-range reputation value the majority of the time on the prosumer side; (ii) we propose a bounded reformulation that is in [0,1] by construction, not by post-hoc clipping; (iii) we test learned weights against grid-stress targets outside the score's inputs, held out by participant, and show that a measurement-only score can rank a participant's own days correctly while mis-ranking participants, because it cannot see network position; we then define [1]'s unspecified distance term as a network impedance each meter estimates for itself, which reverses the mis-ranking; (iv) we propose and validate a trade-reliability reputation layer with no equivalent in [1]; (v) the on-chain-relevant parts are implemented as Solidity smart contracts, cross-validated against the Python reference implementation.

---

## II. Related Work

Existing smart-grid/EV-charging reputation schemes are predominantly feedback- or rating-based — belief-propagation trust [4], subjective-logic frameworks [5], and blockchain-executed rating consensus [6], [7] — vulnerable to rating manipulation and providing only qualitative signals. [1]'s measurement-grounded, multi-parameter approach is the direct basis for this work. RBT [8], [1]'s own primary comparison point, scores transactional behavior (as seller/buyer/consensus node), whereas [1] scores grid impact from meter measurements; neither models delivery-commitment reliability (accuracy, timeliness, cancellation, disputes) as a reputation input — the gap this paper's trade-reliability layer addresses. *(A fuller literature survey is given in the journal version.)*

---

## III. Methodology

### A. Base Model and Identified Limitations

Consumer reputation (following [1]'s Eq. 3-5) is $S_c = w_{c1}/I_p + w_{c2}(E_d-E_a)/E_d$, moving-averaged as $R_{c,t}=\alpha S_c+\beta R_{c,t-1}$. Prosumer reputation (Eq. 6-9) is $S_p = w_{p1}/((M_k-\bar{M_k})/\bar{M_k}) + w_{p2}(E_E-E_I)/E_I$, where $M_k=E_E \times d$ is a voltage-rise "momentum" term. Both are normalized and mapped through a 95%-threshold pricing rule. We implement these equations as published (`src/reputation.py`) and evaluate them on metered consumer data and a public simulated prosumer benchmark (Section IV): the momentum term's reciprocal is unbounded near its own zero-deviation point (a *good* physical outcome that breaks the math), and neither score is constrained before being fed into pricing logic that assumes a $[0,1]$-bounded input.

### B. Bounded Reformulation and Weight Calibration

Each raw indicator is passed through a logistic squash $\text{squash}(x;k)=1/(1+e^{-kx})$, calibrated so benchmark behavior maps to 0.5. Because every term and the weights-that-sum-to-1 are now bounded, the combined score — and the moving average built from it — is in $[0,1]$ by convexity, not by clipping (`src/reputation_v2.py`). To test whether [1]'s arbitrary weights can be learned, we fit them (101-point grid search, `src/weight_optimizer.py`) against targets the score does not use as inputs. Consumer: measured daily voltage sag at the household's connection point, from the same loggers (within every household, voltage falls as its own current rises). Prosumer: the voltage rise and sag each bus's injections from the dataset cause at its own connection point, from AC power flow on the CIGRE MV benchmark feeder with the dataset's buses mapped to the same-index CIGRE buses (`src/grid_voltage_impact.py`). Every result is evaluated leave-one-participant-out, with everything data-derived refit per fold, and with Spearman rank agreement alongside MSE, since reputation is used to rank participants.

*Network position.* [1]'s momentum term $M_k = E_E \times d$ leaves the distance $d$ unspecified. Each meter can estimate its own position: between consecutive 5-minute intervals, a step $\Delta I$ in the household's own current produces $\Delta V \approx -Z\,\Delta I$, so we estimate its Thevenin impedance as $\hat{Z} = \operatorname{median}(-\Delta V/\Delta I)$ over steps of at least 1 A, per phase. First differences, unlike levels, are not confounded by neighbors' evening load. The household's own peak voltage drop $\hat{Z} \times I_p$ then replaces raw peak current in the bounded score (`src/network_position.py`). To keep $\hat{Z}$ from being estimated on a scored day, it is fit on the first half of each household's days and every score is evaluated on the second half.

*Note on fidelity to [1]:* the typeset Eq. 8 of [1] places 1 over the nested fraction $(M_k-\bar{M_k})/\bar{M_k}$, the same layout as Eq. 3's $1/I_p$ term; we implement exactly this form, so the instability reported in Section III-A is a property of Eq. 8 as published. Where [1] is silent, we set the term to 0 when $M_k=\bar{M_k}$ (where it is undefined) and approximate the distance $d$ in $M_k=E_E\times d$ by the bus's topological index, since the dataset has no line-length field.

### C. Trade-Reliability Reputation Layer

A second, independent score answering a question the base scheme does not: will this counterparty honor a specific trade? Four indicators, each already a bounded ratio: delivery accuracy (ratio-of-sums over a trade window, not a mean of per-trade ratios, which is unstable with small-denominator trades); timeliness (a 1-hour grace period for a shortfall to be made up); cancellation rate; dispute rate (auto-triggered on failure, plus a small injected independent rate). Combined with the same weighted-sum-plus-moving-average structure (`src/trade_reliability.py`); its weights are fit to a buyer-harm index that is itself a function of the four indicators, since no independent trade outcome exists, so they encode stated priorities rather than an empirical finding. Validated on (i) synthetic seller archetypes of known reliability (reliable/flaky/strategic-canceller) and (ii) an illustration on a 13-bus distribution network dataset's [9] hourly export against a leave-one-day-out climatology forecast.

### D. Blockchain Implementation

Two Solidity contracts. `TradeReliability.sol` is a full, exact on-chain port (pure fixed-point ratio arithmetic, no approximation needed). `GridReputation.sol` implements the weighted combination, moving average, and threshold pricing on-chain, accepting the already-squashed indicators as input from an off-chain oracle/meter — matching [1]'s own "offloaded to edge devices" architecture, since Solidity has no native exponential function. Both enforce boundedness via `require()` as an on-chain invariant. **Both contracts restrict their score-submission functions to a registered oracle address (or, for trade-reliability, the seller themselves)** — an access-control gap that, in an earlier version, let any address overwrite any participant's reputation, was caught in self-review, and is now covered by dedicated regression tests. Both are cross-validated against the Python reference implementation via generated fixtures (`blockchain/`).

---

## IV. Results

### A. Model Comparison Results

All results are recomputed from the raw data by `experiments/unified_results_table.py` (Tables I, III) and `experiments/heldout_weight_validation_experiment.py` (Table II); nothing below is manually transcribed.

**Table I — Reputation stability (consumer: metered data; prosumer: simulated benchmark):**

| Model variant | % in [0,1] (C) | Range (C) | % in [0,1] (P) | Range (P) |
|---|---|---|---|---|
| Base paper, as specified | 66.4% | [-1.08, 1.00] | 25.7% | [-0.89, 1.00] |
| + Bounded terms, default weights | 100.0% | [0.28, 0.63] | 100.0% | [0.26, 0.63] |
| + Bounded terms, learned weights | 100.0% | [0.46, 0.53] | 100.0% | [0.22, 0.67] |

**Table II — Learned vs. equal weights against independent voltage targets, held out by participant.** Reduction is in MSE relative to 0.5/0.5; Spearman is between score and target, pooled (between participants) and averaged over each participant's own days (within).

| Domain | Learned $w_1$ | Held-out MSE reduction (folds won) | Spearman between, equal → learned | Spearman within, equal → learned |
|---|---|---|---|---|
| Consumer (voltage sag) | 1.00 (CI [0.85, 1.00]) | 6.8% (6/8) | +0.06 → **-0.40** | +0.05 → **+0.32** |
| Prosumer (power-flow impact) | 0.62 (CI [0.35, 0.90]) | **-30.3%** (1/5) | +0.13 → +0.13 | +0.41 → +0.41 |

Consumer weight learning puts all weight on peak current in every fold. That improves the ranking of each household's own days by voltage stress, in all 8 households, but reverses the ranking *between* households: the sag a household sees depends on its network position, which a score built from its own meter readings cannot observe. The MSE reduction comes from matching the target's level, not its ordering. Prosumer weights do not generalize to an unseen bus, and we retain equal weights; the prosumer dataset also has little independent variation (one PV profile shared by all buses, weekday-repeating loads). Input-based stress proxies give the same qualitative picture; their in-sample reductions (11.5% consumer, 0.6% prosumer) overstate held-out performance.

The estimated impedances (0.19-1.18 Ω) rank households identically when estimated from either half of the data, and the household with the worst sags but little current has the highest impedance. On the held-out second half (60 household-days), replacing peak current with own voltage drop moves the between-household Spearman from -0.44 to +0.34, with within-household ranking unchanged (+0.26), and the reversal holds in all five robustness settings tested. With only eight households the 90% household-cluster bootstrap interval still includes zero ([-0.32, +0.74]), so the improvement is not statistically established. Impedance alone ranks voltage stress best (+0.77, [+0.17, +0.93]): between households, stress is mostly a matter of where a household is connected, so a score that includes $\hat{Z}$ partly prices location, and whether that belongs in reputation or in a location-dependent tariff is a fairness choice (`experiments/network_position_experiment.py`).

Trade-reliability archetype separation margin (reliable $R$ − flaky $R$) improves from 0.217 (equal weights) to 0.251 (learned weights) on one 30-day simulation. Under learned weights, the ordering reliable (0.878) > strategic-canceller (0.706) > flaky (0.627) is correctly reproduced, including correctly penalizing the strategic-canceller's defensive-cancellation gaming strategy despite its good per-trade accuracy. This shows the construct behaves as designed; the archetypes and the harm index are both ours, so it is not evidence of real-world validity.

**Table III — Blockchain cross-validation and gas cost (100 transaction instances):**

| Transaction | mean gas | Transaction | mean gas |
|---|---|---|---|
| `commitTrade` | 129,301 | `commitWindowUpdate` | 41,838 |
| `confirmDelivery` | 72,496 | `submitScore` | 37,540 |

18/18 tests pass, including cross-validation cases confirming Solidity output matches the Python reference within fixed-point rounding tolerance (±2 of 1e6), and two regression tests confirming the access-control fix (unauthorized callers revert).

### B. Comparative Analysis

**Table IV — Proposed model vs. the base paper [1] and its own baseline, RBT [8]** (RBT row reflects what [1] reports about it; not independently re-implemented here):

| Aspect | RBT [8] (per [1]) | Base paper [1] | Proposed |
|---|---|---|---|
| Score bounded | Not stated ([1]'s $0.5\pm0.1$ range is not explicitly attributed) | Not guaranteed (66.4%/25.7% in-range) | $[0,1]$ by construction (100%) |
| Weights | Not specified | Arbitrary ("randomly selected") | Tested held-out: consumer helps within, not between participants; prosumer equal weights retained |
| Trade reliability | Partial (role success ratio) | Not modeled | Dedicated 4-metric construct (simulated outcomes) |
| Validation data | Not detailed | Prosumer: 1 simulated day (not public), GAN-augmented | Prosumer: 7 days of a public simulated dataset, one shared PV profile |

### C. Performance Analysis

**Computation.** Weight calibration completes in <0.03 s per domain (single-threaded, no GPU); full bootstrap robustness characterization (500/500/300 resamples) completes in 11.5 s total across all three domains — over 9x faster than the 106 s spent parsing the legacy Excel-format meter exports used for replication, a property of the dataset file format, not the algorithm.

**Blockchain scalability.** `commitWindowUpdate`'s gas cost vs. trade-window size (1–100 trades, fresh seller per trial to isolate the effect from one-time cold-storage cost) fits $\text{gas} \approx 73{,}583 + 7{,}094 \times n$ essentially exactly ($R^2\approx1.000$), confirming linear $O(n)$ scaling with direct measurement rather than code inspection alone — a 100-trade window costs roughly 10x a 1-trade window, not more.

**Convergence.** Eq. 2's moving average is a geometric recurrence; with $\alpha=\beta=0.5$ and both terms bounded in $[0,1]$, reputation reaches within 0.01 of steady state in at most $\lceil\log(0.01)/\log(0.5)\rceil=7$ sessions from any starting point — an analytical guarantee enabled specifically by the bounded reformulation (Section III-B).

**Limitations.** Sample sizes are small (8 consumer households, 5 prosumer buses over 7 days, 14 trade-reliability seller-day windows), and the 13-bus prosumer dataset — a public simulated scenario dataset substituting for [1]'s non-public simulated one — shares one PV profile across all buses, so prosumer results are benchmark results, not claims about metered prosumers. The consumer voltage-sag target also reflects upstream conditions; the prosumer target is computed on a benchmark feeder, not measured. The impedance term rests on eight households, is measured at the same connection point as the voltage-sag target (separated in time, not in physics), and is untested on prosumers, whose dataset has no voltage measurements. Cancellation/dispute behavior has no real-world ground truth and remains simulated; gas cost is reported (network-independent) but latency is not (requires real-testnet deployment, deferred pending credentials). Full discussion in the journal version.

---

## V. Conclusion

We show a recent blockchain-based P2P energy-trading reputation scheme produces an out-of-range score the majority of the time on its prosumer side when implemented as published, and that a bounded reformulation removes this by construction. Learning its weights against independent voltage targets shows that a measurement-only score can rank a participant's own behavior correctly while mis-ranking participants against each other, because it cannot see network position. We add a trade-reliability score that behaves as designed under simulation, with both scores implemented and cross-validated as Solidity smart contracts. A meter-estimated network impedance gives [1]'s distance term a measurable definition and reverses the mis-ranking, though eight households cannot establish this statistically. Future work: the impedance term on more households and on metered prosumers, a reputation-and-tariff design that settles what share of network stress a participant should answer for, datasets with per-bus PV and real trade outcomes, and a real-testnet latency comparison.

---

## References

[1] C. Yapa, C. de Alwis, U. Wijewardhana, M. Liyanage, and J. Ekanayake, "Empowering P2P Energy Networks: A Blockchain-Based Multi-Parameter Reputation Management System for Grid Enhancement," *IEEE Open Access J. Power Energy*, vol. 12, pp. 614-624, 2025, doi: 10.1109/OAJPE.2025.3603938.

[2] M. B. Mollah et al., "Blockchain for future smart grid: A comprehensive survey," *IEEE Internet Things J.*, vol. 8, no. 1, pp. 18-43, Jan. 2021.

[3] D. Almeida, S. Abeysinghe, M. P. Ekanayake, R. I. Godaliyadda, J. Ekanayake, and J. Pasupuleti, "Generalized approach to assess and characterise the impact of solar PV on LV networks," *Int. J. Electr. Power Energy Syst.*, vol. 121, Oct. 2020, Art. no. 106058.

[4] E. Ayday and F. Fekri, "Iterative trust and reputation management using belief propagation," *IEEE Trans. Depend. Secure Comput.*, vol. 9, no. 3, pp. 375-386, May 2012.

[5] X. Huang, R. Yu, J. Kang, and Y. Zhang, "Distributed reputation management for secure and efficient vehicular edge computing and networks," *IEEE Access*, vol. 5, pp. 25408-25420, 2017.

[6] O. Samuel and N. Javaid, "GarliChain: A privacy preserving system for smart grid consumers using blockchain," *Int. J. Energy Res.*, vol. 46, no. 15, pp. 21643-21659, Dec. 2022.

[7] M. M. Badr et al., "Smart parking system with privacy preservation and reputation management using blockchain," *IEEE Access*, vol. 8, pp. 150823-150843, 2020.

[8] T. Wang, J. Guo, S. Ai, and J. Cao, "RBT: A distributed reputation system for blockchain-based peer-to-peer energy trading with fairness consideration," *Appl. Energy*, vol. 295, Aug. 2021, Art. no. 117056.

[9] Almeida et al., "Evolutionary Algorithms for Energy Scheduling under uncertainty considering Multiple Aggregators," in *Proc. 2021 IEEE Congr. Evol. Comput. (CEC)*, 2021, pp. 225-232, doi: 10.1109/CEC45853.2021.9504942. Dataset: Zenodo record 4399670. (Full author list not independently confirmed — verify before submission. This is a GECAD/Polytechnic of Porto group publication, distinct from the Almeida co-authoring ref. [3], a Sri Lanka/Cardiff-affiliated group.)

---

*Compiled from: `src/reputation.py`, `src/reputation_v2.py`, `src/weight_optimizer.py`, `src/bootstrap.py`, `src/trade_reliability.py`, `src/trade_simulator.py`, `blockchain/contracts/*.sol`, `blockchain/scripts/measureGasScaling.js`, `experiments/*.py` (including `measure_timing.py`). Full-length treatment: `journal_paper.md`. Project documentation: `../README.md`.*
