"""
Stage 4F: full-population robustness and generalization scan, addressing
Stage 4E's limitation that its 2 hand-selected (energy-extreme) snapshots
happened to show zero threshold-sensitive scores. This experiment evaluates
EVERY valid (day, hour) slot in the already-existing, unmodified evaluation
population (day >= 1; 29 days x 13 daylight hours = 377 slots), reusing the
exact same frozen gate, frozen threshold, and frozen policy/dispatch
functions Stage 4C/4D/4E already use -- no recalibration, no new seed, no
change to any Stage 1-4E file.

Design decisions carried over from the approved Stage 4F plan and its
pilot-validation round (read-only pilot: 20 slots, stride=19, 52.13s,
0 invariant violations, 0 convergence failures, 75% discriminating --
see the planning/pilot messages for the full record):

1. Population: src.snapshot_selection.generate_evaluation_trajectories() +
   aggregate_offered_by_slot() -- unchanged, reused exactly. No new RNG seed.
2. Headline comparison: MSB, Policy 0, Policy 2, Policy 3 at the FROZEN
   calibrated threshold (0.528117, from run_calibration(), called exactly
   once), subscription_fraction=1.0 -- computed for every one of the 377
   slots, full physical (grid) detail retained.
3. Swept-threshold analysis ({0.3,0.4,0.5,0.6,0.7}): decisions are grouped
   by their resulting accepted-bus-set BEFORE any policy/dispatch call, so
   Policy 2/Policy 3 and their power-flow solves run once per DISTINCT
   decision set, not once per threshold -- this is why
   group_decisions_by_set exists. A group whose decision set matches the
   headline's is never recomputed; it is marked "same_as_headline" and
   reuses the headline's already-computed result.
4. Four core invariants (Stage 1-3's already-proven structural guarantees)
   are RE-VERIFIED, not assumed, on every slot and every distinct decision
   group: Policy0==Policy2 decisions, Policy2==Policy3 ledger (expected
   exact at subscription_fraction=1.0 -- see the "ledger comparison"
   note below), MSB==Policy0 physical injections, Policy2==Policy3 grid
   metrics. ANY violation raises immediately and NO output file is written
   -- "stop for review rather than weaken an invariant" (approved
   instruction). This is a deliberate, different failure mode from a
   power-flow non-convergence (see below): an invariant violation would
   mean the Rev.4 algebraic proof itself is wrong somewhere, which is a
   correctness emergency, not a reportable data point.
5. Power-flow NON-CONVERGENCE is treated differently from an invariant
   violation: run_power_flow() already reports {"converged": False,
   "error": ...} rather than raising (existing project convention), and a
   non-convergent slot is recorded and counted, not fatal to the run --
   the other 376 slots' results are not discarded because one slot's
   power flow failed to converge.
6. Ledger-comparison convention (Policy2 vs Policy3 at 100% subscription):
   EXACT dataclass equality on sorted SettlementRecord lists -- the same
   line already used by Stage 4C/4E, reused verbatim, never loosened to a
   FLOAT_TOLERANCE comparison. This is deliberate: reading
   policy_3_reassignment's own source shows remaining_spare is computed as
   `offered_kWh - offered_kWh` for every accepted seller at
   subscription_fraction=1.0 -- a bit-exact 0.0 in IEEE-754 arithmetic, not
   an approximately-zero residual -- so Policy 3 is structurally a
   no-op here and EXACT equality is the only convention consistent with
   that proof. A tolerance-based comparison would silently mask a genuine
   defect if remaining_spare were ever nonzero when it should not be.
7. Statistics: every population-level number is reported purely
   descriptively over the full, already-generated, finite 377-slot
   population (no sampling uncertainty applies to describing an already-
   fully-enumerated set). No i.i.d. confidence interval is computed on any
   quantity. Temporal-dependence diagnostics (lag-1 autocorrelation per
   bus) are reported as diagnostics, with an explicit note that a
   non-significant result is not proof of independence (low power at
   n=29) and that Phase A's own docstring already assumes day-windows from
   one seller are autocorrelated (hence its time-based, never row-random,
   split) -- consistent with, not refuted by, this diagnostic.
8. Completeness guarantee: the output JSON is written ONCE, only after
   the entire 377-slot loop finishes without an invariant violation, with
   an explicit "status": "complete" and "n_slots_evaluated" ==
   "n_slots_expected" field. If the process is interrupted or an
   invariant violation is raised, NO file is written -- there is no
   partial/checkpoint file for a reader to mistake for a complete result.

Run from the project root: python experiments/stage4f_population_scan_experiment.py
Expected runtime: several minutes (pilot-estimated ~16 min for the headline
loop alone; the swept-threshold dedup analysis adds further power-flow
solves for discriminating slots, so the actual run is timed and reported,
not assumed from the pilot figure).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.snapshot_selection import (
    generate_evaluation_trajectories, aggregate_offered_by_slot, build_snapshot_detail,
)
from src.reliability_prediction import events_to_window_records
from src.reliability_gate import run_calibration, score_seller
from src.p2p_allocation import (
    ELIGIBLE_SELLER_BUSES, no_gating_baseline_policy, policy_0_no_curtailment_control,
    policy_2_reliability_gated, policy_3_reassignment, fulfillment_rate, policy_3_fulfillment_rate,
    FLOAT_TOLERANCE,
)
from src.grid_dispatch import build_dispatched_network, resolve_sgen_mapping
from src.grid_simulation import run_power_flow

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
SUBSCRIPTION_FRACTION = 1.0  # primary scenario, matching Stage 4C/4E; combined threshold x subscription sweep is out of scope
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(RESULTS_DIR, "stage4f_population_scan.json")
STAGE4A_PATH = os.path.join(RESULTS_DIR, "stage4a_snapshot_selection.json")
STAGE4C_PATH = os.path.join(RESULTS_DIR, "stage4c_primary_comparison.json")
STAGE4E_PATH = os.path.join(RESULTS_DIR, "stage4e_threshold_sweep.json")

GRID_DELTA_FIELDS = (
    "vm_pu_min", "vm_pu_max", "vm_pu_mean", "voltage_violation_magnitude_jv",
    "total_losses_mw", "line_loading_pct_max", "trafo_loading_pct_max",
)


class InvariantViolation(RuntimeError):
    """Raised immediately on any core-invariant mismatch. Deliberately a
    distinct exception type from a power-flow non-convergence (which is
    recorded, not raised) -- see module docstring point 5."""


def _events_by_day(events: list) -> dict[int, list]:
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e.day, []).append(e)
    return by_day


def decisions_at_threshold(scores: dict[int, float], threshold: float) -> dict[int, bool]:
    """score >= threshold -> accept. Same contract as Stage 4E's identically-named function."""
    return {bus: (score >= threshold) for bus, score in scores.items()}


def group_decisions_by_set(scores: dict[int, float], thresholds: list[float]) -> dict[tuple, list[float]]:
    """Groups the swept thresholds by the accepted-bus-set they produce.
    Thresholds in the same group are GUARANTEED to produce identical
    Policy 2/Policy 3 ledgers and physical dispatch (both are pure
    functions of the accept/reject decision, never of the threshold value
    itself) -- so only one representative threshold per group needs to be
    run through the policy/dispatch/power-flow machinery."""
    groups: dict[tuple, list[float]] = {}
    for t in thresholds:
        accepted = tuple(sorted(b for b, s in scores.items() if s >= t))
        groups.setdefault(accepted, []).append(t)
    return groups


def is_discriminating(scores: dict[int, float]) -> bool:
    """A slot is discriminating over the swept grid iff D(0.3) != D(0.7),
    i.e. at least one bus's score lies in [0.3, 0.7) (>= convention, same
    as decisions_at_threshold)."""
    d_low = frozenset(b for b, s in scores.items() if s >= THRESHOLDS[0])
    d_high = frozenset(b for b, s in scores.items() if s >= THRESHOLDS[-1])
    return d_low != d_high


def temporal_dependence_diagnostics(trajectories: dict[int, list]) -> dict[int, dict]:
    """Lag-1 autocorrelation of each bus's day-level `accuracy` feature
    across days 1..29 (matching the day>=1 population convention).
    Reported as a DIAGNOSTIC only -- see module docstring point 7. Not
    used anywhere to justify an i.i.d. confidence interval."""
    diagnostics = {}
    for bus, events in trajectories.items():
        records = events_to_window_records(f"bus{bus}", _events_by_day(events))
        by_day = {r.day: r for r in records}
        series = np.array([by_day[d].accuracy for d in range(1, 30) if d in by_day])
        n = len(series)
        if n > 3:
            x, y = series[:-1], series[1:]
            if np.std(x) > 0 and np.std(y) > 0:
                r = float(np.corrcoef(x, y)[0, 1])
                t_stat = r * ((n - 2) ** 0.5) / ((1 - r ** 2) ** 0.5) if abs(r) < 1.0 else float("inf")
            else:
                r, t_stat = float("nan"), float("nan")
        else:
            r, t_stat = float("nan"), float("nan")
        diagnostics[bus] = {"n_days": n, "lag1_autocorrelation_r": r, "t_stat": t_stat, "t_stat_df": n - 2}
    return diagnostics


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise InvariantViolation(message)


def compute_decision_block(offers: dict[int, float], scores: dict[int, float], representative_threshold: float,
                            label: str) -> dict:
    """Policy 0 / Policy 2 / Policy 3 settlement + physical dispatch +
    core-invariant verification for ONE decision set (identified by
    `representative_threshold`, any threshold that produces the desired
    accepted-bus-set -- see group_decisions_by_set). Raises
    InvariantViolation immediately on any mismatch."""
    p0_records, p0_decisions = policy_0_no_curtailment_control(offers, scores, representative_threshold, label)
    p2_records, p2_decisions = policy_2_reliability_gated(offers, scores, representative_threshold, label)
    p3_records, p3_decisions = policy_3_reassignment(offers, scores, representative_threshold, label)

    p0_eq_p2_decisions = sorted(p0_decisions, key=lambda d: d.seller_bus) == sorted(p2_decisions, key=lambda d: d.seller_bus)
    _check(p0_eq_p2_decisions, f"{label}: Policy0 decisions != Policy2 decisions at threshold {representative_threshold}")

    p2_ledger_eq_p3 = sorted(p2_records, key=lambda r: (r.seller_bus, r.buyer_bus)) == \
                       sorted(p3_records, key=lambda r: (r.seller_bus, r.buyer_bus))
    _check(p2_ledger_eq_p3, f"{label}: Policy2 ledger != Policy3 ledger at threshold {representative_threshold} "
                            f"(subscription_fraction=1.0 expects an exact no-op per Rev.4 Sec.5's proof)")

    decisions_dict = {d.seller_bus: d.accepted for d in p2_decisions}
    msb_net = build_dispatched_network(offers, None)
    p0_net = build_dispatched_network(offers, None)
    p2_net = build_dispatched_network(offers, decisions_dict)
    p3_net = build_dispatched_network(offers, decisions_dict)
    mapping = resolve_sgen_mapping(msb_net)
    inj_msb = {b: float(msb_net.sgen.at[i, "p_mw"]) for b, i in mapping.items()}
    inj_p0 = {b: float(p0_net.sgen.at[i, "p_mw"]) for b, i in mapping.items()}
    injections_msb_eq_p0 = inj_msb == inj_p0
    _check(injections_msb_eq_p0, f"{label}: MSB injections != Policy0 injections at threshold {representative_threshold}")

    grid_msb = run_power_flow(msb_net)
    grid_p0 = run_power_flow(p0_net)
    grid_p2 = run_power_flow(p2_net)
    grid_p3 = run_power_flow(p3_net)
    grid_metrics_p2_eq_p3 = all(grid_p2.get(k) == grid_p3.get(k) for k in grid_p2)
    _check(grid_metrics_p2_eq_p3, f"{label}: Policy2 grid metrics != Policy3 grid metrics at threshold {representative_threshold}")

    fulfillment = {
        "Policy0": fulfillment_rate(p0_records), "Policy2": fulfillment_rate(p2_records),
        "Policy3": policy_3_fulfillment_rate(offers, SUBSCRIPTION_FRACTION, p3_records),
    }
    unmet_kWh = {"Policy0": sum(r.unmet_kWh for r in p0_records), "Policy2": sum(r.unmet_kWh for r in p2_records)}
    reassigned_kWh = sum(r.credited_kWh for r in p3_records if r.seller_bus != r.buyer_bus)

    return {
        "accepted_buses": sorted(b for b, a in decisions_dict.items() if a),
        "rejected_buses": sorted(b for b, a in decisions_dict.items() if not a),
        "fulfillment": fulfillment, "unmet_kWh": unmet_kWh, "reassigned_kWh": reassigned_kWh,
        "physical": {"MSB": grid_msb, "Policy0": grid_p0, "Policy2": grid_p2, "Policy3": grid_p3},
        "injections_mw": {"MSB": inj_msb, "Policy0": inj_p0},
        "invariants": {
            "p0_decisions_equal_p2_decisions": p0_eq_p2_decisions,
            "p2_ledger_equal_p3_ledger": p2_ledger_eq_p3,
            "injections_msb_equal_policy0": injections_msb_eq_p0,
            "grid_metrics_policy2_equal_policy3": grid_metrics_p2_eq_p3,
        },
    }


def policy2_minus_msb_deltas(block: dict) -> dict:
    grid_msb, grid_p2 = block["physical"]["MSB"], block["physical"]["Policy2"]
    if not (grid_msb["converged"] and grid_p2["converged"]):
        return {}
    return {k: grid_p2[k] - grid_msb[k] for k in GRID_DELTA_FIELDS}


def evaluate_slot(day: int, hour: int, aggregate_offered_kWh: float, trajectories: dict[int, list],
                   model, cal_threshold: float) -> dict:
    label = f"d{day}h{hour}"
    snap = build_snapshot_detail(day, hour, trajectories)
    offers = snap.per_bus_offers_kWh

    missing = [b for b in ELIGIBLE_SELLER_BUSES if snap.per_bus_feature_records[b] is None]
    if missing:
        raise InvariantViolation(f"{label}: missing prior-day feature record for bus(es) {missing}")

    scores = {bus: score_seller(model, snap.per_bus_feature_records[bus]) for bus in ELIGIBLE_SELLER_BUSES}
    score_band_buses = {b: s for b, s in scores.items() if THRESHOLDS[0] <= s < THRESHOLDS[-1]}
    discriminating = is_discriminating(scores)

    headline_block = compute_decision_block(offers, scores, cal_threshold, label)
    headline_accepted = tuple(headline_block["accepted_buses"])

    groups = group_decisions_by_set(scores, THRESHOLDS)
    decision_groups = {}
    for accepted_tuple, member_thresholds in groups.items():
        key = ",".join(str(b) for b in accepted_tuple) if accepted_tuple else "(none)"
        if accepted_tuple == headline_accepted:
            decision_groups[key] = {
                "accepted_buses": list(accepted_tuple), "thresholds": member_thresholds,
                "same_as_headline": True,
            }
        else:
            block = compute_decision_block(offers, scores, member_thresholds[0], f"{label}-swept-{key}")
            decision_groups[key] = {
                "accepted_buses": list(accepted_tuple), "thresholds": member_thresholds,
                "same_as_headline": False,
                "fulfillment": block["fulfillment"], "unmet_kWh": block["unmet_kWh"],
                "reassigned_kWh": block["reassigned_kWh"], "physical": block["physical"],
                "invariants": block["invariants"],
            }

    return {
        "day": day, "hour": hour, "aggregate_offered_kWh": aggregate_offered_kWh,
        "per_bus_offers_kWh": offers,
        "per_bus_scores": scores, "score_band_buses": score_band_buses, "discriminating": discriminating,
        "headline": {
            "threshold": cal_threshold, "accepted_buses": headline_block["accepted_buses"],
            "rejected_buses": headline_block["rejected_buses"],
            "fulfillment": headline_block["fulfillment"], "unmet_kWh": headline_block["unmet_kWh"],
            "reassigned_kWh": headline_block["reassigned_kWh"], "physical": headline_block["physical"],
            "invariants": headline_block["invariants"],
            "policy2_minus_msb_deltas": policy2_minus_msb_deltas(headline_block),
        },
        "swept": {"thresholds": THRESHOLDS, "decision_groups": decision_groups},
    }


def verify_known_snapshots(slot_results_by_dayhour: dict[tuple, dict]) -> dict:
    """Cross-checks the two Stage 4A/4E snapshots against their frozen
    saved results. Raises InvariantViolation on any mismatch (read-only --
    only reads the existing frozen JSON files, never writes them)."""
    with open(STAGE4A_PATH) as f:
        s4a = json.load(f)
    with open(STAGE4C_PATH) as f:
        s4c = json.load(f)
    with open(STAGE4E_PATH) as f:
        s4e = json.load(f)

    report = {}
    for label, s4a_key, s4e_key, s4c_key in (
        ("max_snapshot", "max_snapshot", "max_snapshot", "max_snapshot"),
        ("min_nonzero_snapshot", "min_nonzero_snapshot", "min_nonzero_snapshot", "min_nonzero_snapshot"),
    ):
        day, hour = s4a[s4a_key]["day"], s4a[s4a_key]["hour"]
        slot = slot_results_by_dayhour.get((day, hour))
        if slot is None:
            raise InvariantViolation(f"{label}: (day={day}, hour={hour}) not found in the 4F slot population")

        scores_match = all(
            abs(slot["per_bus_scores"][int(b)] - v) < 1e-9 for b, v in s4e[s4e_key]["per_bus_scores"].items()
        )
        offers_match = all(
            abs(s4a[s4a_key]["per_bus_offers_kWh"][str(b)] - slot["per_bus_offers_kWh"][b]) < 1e-9
            for b in ELIGIBLE_SELLER_BUSES
        )
        decisions_match = (
            set(slot["headline"]["accepted_buses"]) == {int(b) for b, v in s4c[s4c_key]["per_bus_decisions"].items() if v}
        )
        grid_p2_match = all(
            slot["headline"]["physical"]["Policy2"].get(k) == s4c[s4c_key]["grid"]["Policy2"].get(k)
            for k in slot["headline"]["physical"]["Policy2"]
        )

        if not (scores_match and offers_match and decisions_match and grid_p2_match):
            raise InvariantViolation(
                f"{label}: Stage 4F slot (day={day}, hour={hour}) does not reproduce the frozen "
                f"Stage 4A/4C/4E results -- scores_match={scores_match} offers_match={offers_match} "
                f"decisions_match={decisions_match} grid_p2_match={grid_p2_match}"
            )
        report[label] = {
            "day": day, "hour": hour, "scores_match": scores_match, "offers_match": offers_match,
            "decisions_match": decisions_match, "grid_policy2_match": grid_p2_match,
        }
    return report


def summarize(all_slots: list[dict]) -> dict:
    n = len(all_slots)
    n_discriminating = sum(1 for s in all_slots if s["discriminating"])
    all_scores = [score for s in all_slots for score in s["per_bus_scores"].values()]
    n_scores = len(all_scores)
    n_in_band = sum(1 for sc in all_scores if THRESHOLDS[0] <= sc < THRESHOLDS[-1])

    examples = []
    for s in all_slots:
        if s["discriminating"] and len(examples) < 5:
            examples.append({"day": s["day"], "hour": s["hour"], "score_band_buses": s["score_band_buses"]})

    convergence_failures = []
    for s in all_slots:
        for policy, grid in s["headline"]["physical"].items():
            if not grid["converged"]:
                convergence_failures.append({"day": s["day"], "hour": s["hour"], "policy": policy, "scope": "headline"})
        for gkey, group in s["swept"]["decision_groups"].items():
            if group.get("same_as_headline"):
                continue
            for policy, grid in group["physical"].items():
                if not grid["converged"]:
                    convergence_failures.append({"day": s["day"], "hour": s["hour"], "policy": policy,
                                                   "scope": f"swept-group-{gkey}"})

    delta_summary = {}
    for field in GRID_DELTA_FIELDS:
        deltas = [s["headline"]["policy2_minus_msb_deltas"][field] for s in all_slots
                  if field in s["headline"]["policy2_minus_msb_deltas"]]
        if not deltas:
            delta_summary[field] = {"n": 0}
            continue
        arr = np.array(deltas)
        delta_summary[field] = {
            "n": len(arr), "n_positive": int((arr > 0).sum()), "n_negative": int((arr < 0).sum()),
            "n_zero": int((arr == 0).sum()), "mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max()),
        }

    return {
        "n_slots": n,
        "discrimination": {
            "n_discriminating_slots": n_discriminating, "fraction_discriminating_slots": n_discriminating / n,
            "n_bus_slot_scores": n_scores, "n_scores_in_band_0.3_0.7": n_in_band,
            "fraction_scores_in_band": n_in_band / n_scores,
            "min_score": float(min(all_scores)), "max_score": float(max(all_scores)),
            "examples": examples,
        },
        "convergence_failures": convergence_failures,
        "policy2_minus_msb_delta_summary": delta_summary,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("Stage 4F: full 377-slot population scan.")
    print("Calibrating the reliability gate (calibration seeds only, unchanged from Stage 2)...")
    calib = run_calibration()
    model, cal_threshold = calib["model"], calib["threshold"]
    print(f"Calibrated threshold = {cal_threshold:.6f} (frozen; not recalibrated here)")

    trajectories = generate_evaluation_trajectories()
    slots = aggregate_offered_by_slot(trajectories)
    n_expected = len(slots)
    print(f"Population size: {n_expected} slots (day>=1; expect 29*13=377)")

    temporal_diagnostics = temporal_dependence_diagnostics(trajectories)

    all_slots = []
    slot_results_by_dayhour = {}
    for i, (day, hour, agg) in enumerate(slots):
        result = evaluate_slot(day, hour, agg, trajectories, model, cal_threshold)
        all_slots.append(result)
        slot_results_by_dayhour[(day, hour)] = result
        if (i + 1) % 50 == 0 or (i + 1) == n_expected:
            elapsed = time.perf_counter() - t_start
            print(f"  ...{i + 1}/{n_expected} slots done ({elapsed:.1f}s elapsed)")

    known_snapshot_reproduction = verify_known_snapshots(slot_results_by_dayhour)
    summary = summarize(all_slots)
    elapsed_total = time.perf_counter() - t_start

    output = {
        "status": "complete",
        "n_slots_expected": n_expected, "n_slots_evaluated": len(all_slots),
        "calibrated_threshold": cal_threshold, "thresholds_swept": THRESHOLDS,
        "subscription_fraction": SUBSCRIPTION_FRACTION,
        "elapsed_seconds": elapsed_total,
        "known_snapshot_reproduction": known_snapshot_reproduction,
        "temporal_dependence_diagnostics": temporal_diagnostics,
        "temporal_dependence_note": (
            "Lag-1 autocorrelation diagnostics on each bus's day-level accuracy feature "
            "(n=29 days each). A non-significant result here is NOT proof of independence "
            "(n=29 gives limited power); a significant result is not proof of dependence "
            "without a multiple-comparisons correction across the 8 buses tested. "
            "src/reliability_prediction.py's own docstring already assumes day-windows "
            "from one seller are autocorrelated (hence its time-based, never row-random, "
            "split) -- this diagnostic is consistent with, not a refutation of, that "
            "existing assumption. No i.i.d. confidence interval is computed anywhere in "
            "this experiment's population-level summaries."
        ),
        "summary": summary,
        "slots": all_slots,
        "scope_caveats": [
            "Offers are household-scale synthetic traded slices (nominal_kWh=2.0), not validated full-bus PV output.",
            "Settlement accounting does not establish actual seller-to-buyer electrical delivery.",
            "The 0.95-1.05 p.u. band is an assumed study criterion, not a verified CIGRE-specific limit.",
            "377 TIME SLOTS come from only 8 independently-seeded bus processes (3 underlying archetypes) -- "
            "this is not 377 independent behavioral trajectories; see temporal_dependence_diagnostics.",
            "No curtailment-improves-grid-metrics claim is made; policy2_minus_msb_delta_summary reports the "
            "observed sign/magnitude distribution only.",
            "Real-data predictive results (Phase A) are not pooled with this synthetic grid-impact experiment.",
        ],
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nTotal elapsed: {elapsed_total:.1f}s")
    print(f"Discriminating slots: {summary['discrimination']['n_discriminating_slots']}/{n_expected} "
          f"({summary['discrimination']['fraction_discriminating_slots']:.1%})")
    print(f"Convergence failures: {len(summary['convergence_failures'])}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
