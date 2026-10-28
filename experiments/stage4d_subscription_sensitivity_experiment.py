"""
Stage 4D: 50%-subscription sensitivity. Tests whether reassignment
(Policy 3) does anything when accepted sellers retain spare capacity,
using the SAME two snapshots (Stage 4A) and the SAME calibrated gate
(Stage 4C's threshold, recalibrated deterministically here rather than
re-read from a file -- run_calibration() is fully deterministic and
reproduces the identical 0.528117 threshold) -- only subscription_fraction
changes (1.0 -> 0.5). Calibration method and threshold are held fixed so
results isolate the effect of subscription level and reassignment, not a
re-calibrated gate.

Deliberately an independent script (approved tradeoff), not a refactor of
stage4c_primary_comparison_experiment.py -- some duplication is accepted
rather than touching a working, regression-tested Stage 4C file.

BVB is never used as a numerical comparator. MSB/Policy0/Policy2/Policy3
roles are unchanged from Stage 4C. Settlement fulfillment is NEVER
compared between 50% and 100% (the requested-energy denominator differs,
so such a comparison would be meaningless) -- only GRID metrics are
cross-checked against Stage 4C's 100% results (H3), because physical
dispatch does not depend on subscription_fraction at all.

Run from the project root: python experiments/stage4d_subscription_sensitivity_experiment.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.snapshot_selection import select_primary_snapshots
from src.reliability_gate import run_calibration, score_seller
from src.p2p_allocation import (
    ELIGIBLE_SELLER_BUSES, no_gating_baseline_policy, policy_0_no_curtailment_control,
    policy_2_reliability_gated, policy_3_reassignment, fulfillment_rate, policy_3_fulfillment_rate,
    FLOAT_TOLERANCE,
)
from src.grid_dispatch import build_dispatched_network, resolve_sgen_mapping
from src.grid_simulation import run_power_flow

SUBSCRIPTION_FRACTION = 0.5
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
STAGE4C_PATH = os.path.join(RESULTS_DIR, "stage4c_primary_comparison.json")


def floats_close(a, b, tol: float = FLOAT_TOLERANCE) -> bool:
    """Tolerance-aware comparison for a single result field: numeric
    fields are compared with abs(a-b) <= tol (reusing the project's
    existing FLOAT_TOLERANCE=1e-9 convention, rather than introducing a
    new tolerance constant); everything else (bool, None, str, list) is
    compared for exact equality."""
    if a is None or b is None:
        return a == b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    return a == b


def verify_h3_cross_stage_consistency(stage4c_key: str, day: int, hour: int, policy2_grid_at_50pct: dict) -> dict:
    """
    H3: Policy 2's grid metrics at 50% subscription must equal Policy 2's
    grid metrics at 100% subscription (Stage 4C), for the same snapshot --
    a consequence of physical dispatch never depending on
    subscription_fraction. Fails LOUDLY (raises), never silently skips,
    if the Stage 4C reference file is missing, lacks the expected key, or
    its recorded snapshot identity (day, hour) does not match the one
    Stage 4D is using.

    Returns a dict of {field: (stage4c_value, stage4d_value)} for every
    field that does NOT match within tolerance -- empty means H3 holds.
    """
    if not os.path.exists(STAGE4C_PATH):
        raise FileNotFoundError(f"Stage 4C reference file not found: {STAGE4C_PATH} -- cannot perform the H3 check")
    with open(STAGE4C_PATH) as f:
        stage4c = json.load(f)
    if stage4c_key not in stage4c:
        raise KeyError(f"Stage 4C JSON has no '{stage4c_key}' entry -- cannot perform the H3 check")

    ref = stage4c[stage4c_key]
    if ref["day"] != day or ref["hour"] != hour:
        raise ValueError(
            f"Snapshot identity mismatch for H3: Stage 4C recorded day={ref['day']}, hour={ref['hour']} "
            f"under '{stage4c_key}', but Stage 4D is using day={day}, hour={hour} -- "
            f"refusing to compare mismatched snapshots"
        )

    ref_policy2_grid = ref["grid"]["Policy2"]
    mismatches = {}
    for key, v100 in ref_policy2_grid.items():
        v50 = policy2_grid_at_50pct.get(key)
        if not floats_close(v100, v50):
            mismatches[key] = (v100, v50)
    return mismatches


def run_snapshot(label: str, stage4c_key: str, snapshot, model, threshold: float) -> dict:
    offers = snapshot.per_bus_offers_kWh
    scores = {bus: score_seller(model, snapshot.per_bus_feature_records[bus]) for bus in ELIGIBLE_SELLER_BUSES}

    # --- Settlement (ledger) at 50% subscription ---
    # MSB's ledger (no_gating_baseline_policy, Stage 1, frozen) has no
    # subscription_fraction parameter at all -- it always requests 100%
    # of offered_kWh. MSB is used here ONLY as the physical reference
    # (H3's logic); its own settlement ledger is not a 50%-comparable
    # fulfillment figure and is reported for transparency only, labeled
    # as such, never compared to Policy 2/3's 50%-subscription fulfillment.
    msb_records = no_gating_baseline_policy(offers, snapshot_id=label)

    p0_records, p0_decisions = policy_0_no_curtailment_control(
        offers, scores, threshold, label, subscription_fraction=SUBSCRIPTION_FRACTION)
    p2_records, p2_decisions = policy_2_reliability_gated(
        offers, scores, threshold, label, subscription_fraction=SUBSCRIPTION_FRACTION)
    p3_records, p3_decisions = policy_3_reassignment(
        offers, scores, threshold, label, subscription_fraction=SUBSCRIPTION_FRACTION)

    decisions_equal_p0_p2 = sorted(p0_decisions, key=lambda d: d.seller_bus) == sorted(p2_decisions, key=lambda d: d.seller_bus)
    decisions_equal_p2_p3 = sorted(p2_decisions, key=lambda d: d.seller_bus) == sorted(p3_decisions, key=lambda d: d.seller_bus)

    # Reassignment detail: a record where seller_bus != buyer_bus is a
    # cross-bus reassignment credit (see policy_3_reassignment). This is
    # the ONLY source of such records; Policy 0/2 never produce them.
    reassignment_records = [r for r in p3_records if r.seller_bus != r.buyer_bus]
    total_reassigned_kWh = sum(r.credited_kWh for r in reassignment_records)
    n_reassignment_records = len(reassignment_records)

    # Fulfillment: Policy 2 never produces a multi-record buyer, so the
    # generic fulfillment_rate() is safe here. Policy 3 requires the
    # dedicated denominator per policy_3_reassignment's own documented
    # accounting subtlety -- the requested-energy denominator counts each
    # buyer's ORIGINAL request exactly once, not once per settlement record.
    fulfillment_p2 = fulfillment_rate(p2_records)
    fulfillment_p3 = policy_3_fulfillment_rate(offers, SUBSCRIPTION_FRACTION, p3_records)
    fulfillment_delta = (fulfillment_p3 - fulfillment_p2) if (fulfillment_p2 is not None and fulfillment_p3 is not None) else None

    # H1: Policy 3 >= Policy 2 is a structural LOWER BOUND (reassignment
    # only ever adds credit), checked here, not forced to be strictly
    # positive -- zero is a valid, reportable outcome.
    h1_lower_bound_holds = fulfillment_delta is None or fulfillment_delta >= -FLOAT_TOLERANCE

    same_denominator = abs(
        sum(r.requested_kWh for r in p2_records) - sum(offers[b] * SUBSCRIPTION_FRACTION for b in offers)
    ) < FLOAT_TOLERANCE

    # --- Physical dispatch (grid); unchanged mechanics from Stage 4C ---
    decisions_dict = {d.seller_bus: d.accepted for d in p2_decisions}
    msb_net = build_dispatched_network(offers, None)
    p0_net = build_dispatched_network(offers, None)
    p2_net = build_dispatched_network(offers, decisions_dict)
    p3_net = build_dispatched_network(offers, decisions_dict)

    mapping = resolve_sgen_mapping(msb_net)
    injections = {
        "MSB": {bus: float(msb_net.sgen.at[idx, "p_mw"]) for bus, idx in mapping.items()},
        "Policy0": {bus: float(p0_net.sgen.at[idx, "p_mw"]) for bus, idx in mapping.items()},
        "Policy2": {bus: float(p2_net.sgen.at[idx, "p_mw"]) for bus, idx in mapping.items()},
        "Policy3": {bus: float(p3_net.sgen.at[idx, "p_mw"]) for bus, idx in mapping.items()},
    }
    injections_msb_eq_p0 = injections["MSB"] == injections["Policy0"]
    injections_p2_eq_p3 = injections["Policy2"] == injections["Policy3"]

    grid = {
        "MSB": run_power_flow(msb_net),
        "Policy0": run_power_flow(p0_net),
        "Policy2": run_power_flow(p2_net),
        "Policy3": run_power_flow(p3_net),
    }
    grid_metrics_p2_eq_p3 = all(floats_close(grid["Policy2"].get(k), grid["Policy3"].get(k)) for k in grid["Policy2"])

    h3_mismatches = verify_h3_cross_stage_consistency(stage4c_key, snapshot.day, snapshot.hour, grid["Policy2"])

    return {
        "label": label, "day": snapshot.day, "hour": snapshot.hour,
        "aggregate_offered_kWh": snapshot.aggregate_offered_kWh,
        "subscription_fraction": SUBSCRIPTION_FRACTION,
        "per_bus_offers_kWh": offers, "per_bus_scores": scores, "threshold": threshold,
        "per_bus_decisions": {d.seller_bus: d.accepted for d in p2_decisions},
        "injections_mw": injections,
        "grid": grid,
        "fulfillment": {
            "Policy2": fulfillment_p2, "Policy3": fulfillment_p3,
            "Policy3_minus_Policy2_delta": fulfillment_delta,
            "total_reassigned_kWh": total_reassigned_kWh,
            "n_reassignment_records": n_reassignment_records,
            "MSB_ledger_note": "MSB always requests 100% of offered_kWh (Stage 1, frozen) -- "
                                "not a 50%-comparable fulfillment figure, reported for transparency only.",
            "MSB_fulfillment_rate_not_comparable": fulfillment_rate(msb_records),
        },
        "unmet_kWh": {
            "Policy2": sum(r.unmet_kWh for r in p2_records),
            "Policy3": sum(r.unmet_kWh for r in p3_records),
        },
        "invariants": {
            "p0_decisions_equal_p2_decisions": decisions_equal_p0_p2,
            "p2_decisions_equal_p3_decisions": decisions_equal_p2_p3,
            "injections_msb_equal_policy0": injections_msb_eq_p0,
            "injections_policy2_equal_policy3": injections_p2_eq_p3,
            "grid_metrics_policy2_equal_policy3": grid_metrics_p2_eq_p3,
            "h1_policy3_fulfillment_ge_policy2": h1_lower_bound_holds,
            "policy2_policy3_share_same_denominator": same_denominator,
            "h3_cross_stage_mismatches": h3_mismatches,
            "h3_holds": len(h3_mismatches) == 0,
        },
    }


if __name__ == "__main__":
    print(f"Stage 4D: 50%-subscription sensitivity (subscription_fraction={SUBSCRIPTION_FRACTION})")
    print("Calibrating the reliability gate (calibration seeds only, same method as Stage 4C)...")
    calib = run_calibration()
    model, threshold = calib["model"], calib["threshold"]
    print(f"Calibrated threshold = {threshold:.6f} (held fixed, not re-swept -- the threshold sweep is Stage 4E)")

    max_snap, min_snap = select_primary_snapshots()
    results = {
        "max_snapshot": run_snapshot("max-snapshot-50pct", "max_snapshot", max_snap, model, threshold),
        "min_nonzero_snapshot": run_snapshot("min-snapshot-50pct", "min_nonzero_snapshot", min_snap, model, threshold),
        "subscription_fraction": SUBSCRIPTION_FRACTION, "threshold": threshold,
        "scope_caveats": [
            "Offers are household-scale synthetic traded slices (nominal_kWh=2.0), not validated full-bus PV output.",
            "Settlement accounting does not establish actual seller-to-buyer electrical delivery.",
            "The 0.95-1.05 p.u. band is an assumed study criterion, not a verified CIGRE-specific limit.",
            "The synthetic population has only 3 archetype trajectories mapped onto 8 eligible buses -- "
            "not 8 independent real-world processes.",
            "Real-data predictive results (Phase A) are not pooled with this synthetic grid-impact experiment.",
            "Fulfillment rates at 50% are NOT compared to Stage 4C's 100% fulfillment rates -- the "
            "requested-energy denominator differs, so such a comparison would be meaningless.",
        ],
    }

    for label in ("max_snapshot", "min_nonzero_snapshot"):
        r = results[label]
        print(f"\n=== {label}: day={r['day']} hour={r['hour']} aggregate_offered_kWh={r['aggregate_offered_kWh']:.4f} "
              f"(subscription={SUBSCRIPTION_FRACTION}) ===")
        print(f"per-bus decisions: {r['per_bus_decisions']}")
        f = r["fulfillment"]
        print(f"Policy2 fulfillment={f['Policy2']}  Policy3 fulfillment={f['Policy3']}  "
              f"delta={f['Policy3_minus_Policy2_delta']}")
        print(f"total_reassigned_kWh={f['total_reassigned_kWh']}  n_reassignment_records={f['n_reassignment_records']}")
        print(f"unmet_kWh: {r['unmet_kWh']}")
        for policy in ("MSB", "Policy0", "Policy2", "Policy3"):
            g = r["grid"][policy]
            print(f"  {policy}: converged={g['converged']} vm_min={g.get('vm_pu_min')} "
                  f"J_V={g.get('voltage_violation_magnitude_jv')} losses_mw={g.get('total_losses_mw')}")
        print(f"invariants: {r['invariants']}")

    out_path = os.path.join(RESULTS_DIR, "stage4d_subscription_sensitivity.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")
