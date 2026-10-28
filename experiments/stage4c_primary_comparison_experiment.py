"""
Stage 4c: the approved 100%-subscription primary comparison. Uses the
Stage 4a-selected max/min-nonzero snapshots, the real calibrated gate
(src.reliability_gate.run_calibration, fit on calibration seeds only),
and the real Stage 1-3 policy functions and Stage 4b dispatch -- no
illustrative/hand-picked decisions (those were Stage 4b's demonstration
only).

Run from the project root: python experiments/stage4c_primary_comparison_experiment.py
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
)
from src.grid_dispatch import build_dispatched_network, resolve_sgen_mapping
from src.grid_simulation import run_power_flow

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_snapshot(label: str, snapshot, model, threshold: float) -> dict:
    offers = snapshot.per_bus_offers_kWh
    scores = {bus: score_seller(model, snapshot.per_bus_feature_records[bus]) for bus in ELIGIBLE_SELLER_BUSES}

    # --- Settlement (ledger) ---
    msb_records = no_gating_baseline_policy(offers, snapshot_id=label)
    p0_records, p0_decisions = policy_0_no_curtailment_control(offers, scores, threshold, label)
    p2_records, p2_decisions = policy_2_reliability_gated(offers, scores, threshold, label)
    p3_records, p3_decisions = policy_3_reassignment(offers, scores, threshold, label)

    # --- Required invariant checks, using the ACTUAL ledger, not assumed ---
    decisions_equal_p0_p2 = sorted(p0_decisions, key=lambda d: d.seller_bus) == sorted(p2_decisions, key=lambda d: d.seller_bus)
    decisions_equal_p2_p3 = sorted(p2_decisions, key=lambda d: d.seller_bus) == sorted(p3_decisions, key=lambda d: d.seller_bus)
    ledger_equal_p2_p3 = sorted(p2_records, key=lambda r: (r.seller_bus, r.buyer_bus)) == \
                         sorted(p3_records, key=lambda r: (r.seller_bus, r.buyer_bus))
    total_reassigned_kWh = sum(r.credited_kWh for r in p3_records if r.seller_bus != r.buyer_bus)

    # --- Physical dispatch (grid), reusing the SAME decisions the ledger just produced ---
    decisions_dict = {d.seller_bus: d.accepted for d in p2_decisions}
    msb_net = build_dispatched_network(offers, None)
    p0_net = build_dispatched_network(offers, None)  # physical layer for Policy 0 == MSB, by design
    p2_net = build_dispatched_network(offers, decisions_dict)
    p3_net = build_dispatched_network(offers, decisions_dict)  # identical decisions -> identical physical dispatch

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
    grid_metrics_p2_eq_p3 = all(grid["Policy2"].get(k) == grid["Policy3"].get(k) for k in grid["Policy2"])

    fulfillment = {
        "MSB": fulfillment_rate(msb_records),
        "Policy0": fulfillment_rate(p0_records),
        "Policy2": fulfillment_rate(p2_records),
        "Policy3": policy_3_fulfillment_rate(offers, 1.0, p3_records),
    }
    unmet_kWh = {
        "MSB": sum(r.unmet_kWh for r in msb_records),
        "Policy0": sum(r.unmet_kWh for r in p0_records),
        "Policy2": sum(r.unmet_kWh for r in p2_records),
        "Policy3": sum(r.unmet_kWh for r in p3_records),
    }

    deltas = {}
    if grid["MSB"]["converged"] and grid["Policy2"]["converged"]:
        for key in ("vm_pu_min", "vm_pu_max", "vm_pu_mean", "voltage_violation_magnitude_jv", "total_losses_mw",
                    "voltage_violations_under", "voltage_violations_over"):
            deltas[key] = grid["Policy2"][key] - grid["MSB"][key]

    return {
        "label": label, "day": snapshot.day, "hour": snapshot.hour,
        "aggregate_offered_kWh": snapshot.aggregate_offered_kWh,
        "per_bus_offers_kWh": offers, "per_bus_scores": scores, "threshold": threshold,
        "per_bus_decisions": {d.seller_bus: d.accepted for d in p2_decisions},
        "injections_mw": injections,
        "grid": grid,
        "fulfillment_rate": fulfillment, "unmet_kWh": unmet_kWh,
        "invariants": {
            "p0_decisions_equal_p2_decisions": decisions_equal_p0_p2,
            "p2_decisions_equal_p3_decisions": decisions_equal_p2_p3,
            "p2_ledger_equal_p3_ledger": ledger_equal_p2_p3,
            "total_kWh_reassigned_by_policy3": total_reassigned_kWh,
            "policy3_reassignment_is_noop_at_100pct": total_reassigned_kWh == 0.0,
            "injections_msb_equal_policy0": injections_msb_eq_p0,
            "injections_policy2_equal_policy3": injections_p2_eq_p3,
            "grid_metrics_policy2_equal_policy3": grid_metrics_p2_eq_p3,
        },
        "policy2_minus_msb_deltas": deltas,
    }


if __name__ == "__main__":
    print("Calibrating the reliability gate (calibration seeds only, unchanged from Stage 2)...")
    calib = run_calibration()
    model, threshold = calib["model"], calib["threshold"]
    print(f"Calibrated threshold = {threshold:.6f} (Youden's J = {calib['youdens_j']:.6f} on threshold_select -- "
          f"an in-sample property of calibration, NOT independent predictive performance)")

    max_snap, min_snap = select_primary_snapshots()
    results = {
        "max_snapshot": run_snapshot("max-snapshot-100pct", max_snap, model, threshold),
        "min_nonzero_snapshot": run_snapshot("min-snapshot-100pct", min_snap, model, threshold),
        "threshold": threshold, "youdens_j_insample": calib["youdens_j"],
        "scope_caveats": [
            "Offers are household-scale synthetic traded slices (nominal_kWh=2.0), not validated full-bus PV output.",
            "Settlement accounting does not establish actual seller-to-buyer electrical delivery.",
            "The 0.95-1.05 p.u. band is an assumed study criterion, not a verified CIGRE-specific limit.",
            "The synthetic population has only 3 archetype trajectories mapped onto 8 eligible buses -- "
            "not 8 independent real-world processes.",
            "Real-data predictive results (Phase A) are not pooled with this synthetic grid-impact experiment.",
        ],
    }

    for label in ("max_snapshot", "min_nonzero_snapshot"):
        r = results[label]
        print(f"\n=== {label}: day={r['day']} hour={r['hour']} aggregate_offered_kWh={r['aggregate_offered_kWh']:.4f} ===")
        print(f"per-bus offers (kWh): {r['per_bus_offers_kWh']}")
        print(f"per-bus scores: { {b: round(s,4) for b,s in r['per_bus_scores'].items()} }")
        print(f"per-bus decisions (accepted): {r['per_bus_decisions']}")
        print(f"fulfillment_rate: {r['fulfillment_rate']}")
        print(f"unmet_kWh: {r['unmet_kWh']}")
        for policy in ("MSB", "Policy0", "Policy2", "Policy3"):
            g = r["grid"][policy]
            print(f"  {policy}: converged={g['converged']} vm_min={g.get('vm_pu_min')} vm_max={g.get('vm_pu_max')} "
                  f"under={g.get('voltage_violations_under')} over={g.get('voltage_violations_over')} "
                  f"J_V={g.get('voltage_violation_magnitude_jv')} "
                  f"line_loading=[{g.get('line_loading_pct_min')},{g.get('line_loading_pct_max')}] "
                  f"line_overload={g.get('line_overload_count')} "
                  f"trafo_loading=[{g.get('trafo_loading_pct_min')},{g.get('trafo_loading_pct_max')}] "
                  f"trafo_overload={g.get('trafo_overload_count')} "
                  f"losses_mw={g.get('total_losses_mw')} losses_kWh_1h={g.get('total_losses_kWh_per_hour')}")
        print(f"invariants: {r['invariants']}")
        print(f"Policy2-minus-MSB deltas: {r['policy2_minus_msb_deltas']}")

    out_path = os.path.join(RESULTS_DIR, "stage4c_primary_comparison.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")
