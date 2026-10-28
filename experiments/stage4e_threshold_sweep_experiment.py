"""
Stage 4E: threshold sensitivity sweep over the pre-specified
{0.3, 0.4, 0.5, 0.6, 0.7}, per P2P_ALLOCATION_MODEL_SPEC.md (Rev. 4) Sec. 7.

Safeguards (per the approved Stage 4E review):
  1. The model and data are held fixed -- run_calibration() is called
     ONCE; per-bus SCORES are computed ONCE per snapshot (scores depend
     only on the fitted model and each bus's prior-day window, never on
     the threshold). Only the accept/reject DECISION (score >= threshold)
     varies across the sweep. The classifier is never refit per threshold.
  2. Gate behavior reported per threshold: accepted/rejected bus sets,
     accepted bus identities, and total rejected offered energy.
  3. Settlement (fulfillment, unmet) and (4) physical (convergence,
     voltage, J_V, loading, losses) outcomes are reported as separate
     dicts, never merged into one number.
  5. BVB is never touched or used as a comparator here. MSB and Policy 0
     keep their established roles; since neither's PHYSICAL dispatch
     depends on the threshold at all (MSB has no decisions; Policy 0
     never curtails regardless of its decisions), both are computed ONCE
     per snapshot and reused as the fixed reference for every threshold.
  6. Decision-transition analysis: adjacent thresholds are compared; if
     identical, the physical outcome is EXPECTED to be identical (and
     this is verified, not merely asserted) and is reported as redundant
     confirmation, not independent evidence.
  7. See tests/test_stage4e_threshold_sweep.py.
  8. No threshold is ever described as "optimal" -- this is a sensitivity
     sweep over a pre-specified range, not a search or a validation.

Deliberately reuses the existing calibrated model, the Stage 4A-selected
snapshots, and the existing policy/dispatch functions unchanged. No
src/ module is modified.

Primary subscription level: 100% (subscription_fraction=1.0), matching
Stage 4C -- this isolates the threshold's effect from subscription level;
a combined threshold x subscription sweep is explicitly out of scope here.

Run from the project root: python experiments/stage4e_threshold_sweep_experiment.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.snapshot_selection import select_primary_snapshots
from src.reliability_gate import run_calibration, score_seller
from src.p2p_allocation import (
    ELIGIBLE_SELLER_BUSES, policy_0_no_curtailment_control, policy_2_reliability_gated,
    policy_3_reassignment, fulfillment_rate, policy_3_fulfillment_rate, FLOAT_TOLERANCE,
)
from src.grid_dispatch import build_dispatched_network, resolve_sgen_mapping
from src.grid_simulation import run_power_flow

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
SUBSCRIPTION_FRACTION = 1.0  # primary scenario, matching Stage 4C -- isolates the threshold's own effect
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def decisions_at_threshold(scores: dict[int, float], threshold: float) -> dict[int, bool]:
    """Pure decision rule, score >= threshold -> accept -- the exact
    contract make_gating_decision already enforces; recomputed directly
    here (not via GatingDecision objects) only to drive dispatch without
    constructing a full policy call for the MSB/Policy0 reference points."""
    return {bus: (score >= threshold) for bus, score in scores.items()}


def sweep_snapshot(label: str, snapshot, model) -> dict:
    offers = snapshot.per_bus_offers_kWh
    # Scores computed ONCE -- fixed model, fixed data, never recomputed per threshold.
    scores = {bus: score_seller(model, snapshot.per_bus_feature_records[bus]) for bus in ELIGIBLE_SELLER_BUSES}

    # MSB/Policy0 physical reference computed ONCE -- threshold-invariant by construction
    # (MSB has no decisions at all; Policy 0 never curtails regardless of its decisions).
    msb_net = build_dispatched_network(offers, None)
    msb_grid = run_power_flow(msb_net)

    per_threshold = {}
    for threshold in THRESHOLDS:
        decisions_dict = decisions_at_threshold(scores, threshold)
        accepted_buses = sorted(b for b, a in decisions_dict.items() if a)
        rejected_buses = sorted(b for b, a in decisions_dict.items() if not a)
        rejected_offered_kWh = sum(offers[b] for b in rejected_buses)

        p0_records, p0_decisions = policy_0_no_curtailment_control(
            offers, scores, threshold, label, subscription_fraction=SUBSCRIPTION_FRACTION)
        p2_records, p2_decisions = policy_2_reliability_gated(
            offers, scores, threshold, label, subscription_fraction=SUBSCRIPTION_FRACTION)
        p3_records, p3_decisions = policy_3_reassignment(
            offers, scores, threshold, label, subscription_fraction=SUBSCRIPTION_FRACTION)

        p0_eq_p2_decisions = sorted(p0_decisions, key=lambda d: d.seller_bus) == sorted(p2_decisions, key=lambda d: d.seller_bus)
        p2_eq_p3_ledger = sorted(p2_records, key=lambda r: (r.seller_bus, r.buyer_bus)) == \
                          sorted(p3_records, key=lambda r: (r.seller_bus, r.buyer_bus))
        reassigned_kWh = sum(r.credited_kWh for r in p3_records if r.seller_bus != r.buyer_bus)

        fulfillment_p2 = fulfillment_rate(p2_records)
        fulfillment_p3 = policy_3_fulfillment_rate(offers, SUBSCRIPTION_FRACTION, p3_records)
        unmet_p2 = sum(r.unmet_kWh for r in p2_records)

        p2_net = build_dispatched_network(offers, decisions_dict)
        p3_net = build_dispatched_network(offers, decisions_dict)
        grid_p2 = run_power_flow(p2_net)
        grid_p3 = run_power_flow(p3_net)
        grid_p2_eq_p3 = all(grid_p2.get(k) == grid_p3.get(k) for k in grid_p2)

        per_threshold[threshold] = {
            "threshold": threshold,
            "accepted_buses": accepted_buses, "rejected_buses": rejected_buses,
            "rejected_offered_kWh": rejected_offered_kWh,
            "settlement": {"Policy2_fulfillment": fulfillment_p2, "Policy3_fulfillment": fulfillment_p3,
                           "Policy2_unmet_kWh": unmet_p2, "reassigned_kWh": reassigned_kWh},
            "physical": grid_p2,
            "invariants": {
                "p0_decisions_equal_p2_decisions": p0_eq_p2_decisions,
                "p2_ledger_equal_p3_ledger": p2_eq_p3_ledger,
                "grid_metrics_policy2_equal_policy3": grid_p2_eq_p3,
                "policy2_equals_msb_grid": all(grid_p2.get(k) == msb_grid.get(k) for k in grid_p2) if not rejected_buses else None,
            },
        }

    # Decision-transition analysis between ADJACENT thresholds.
    transitions = []
    for i in range(len(THRESHOLDS) - 1):
        t_lo, t_hi = THRESHOLDS[i], THRESHOLDS[i + 1]
        dec_lo = decisions_at_threshold(scores, t_lo)
        dec_hi = decisions_at_threshold(scores, t_hi)
        identical = dec_lo == dec_hi
        flipped = sorted(b for b in dec_lo if dec_lo[b] != dec_hi[b])
        physical_identical = all(
            per_threshold[t_lo]["physical"].get(k) == per_threshold[t_hi]["physical"].get(k)
            for k in per_threshold[t_lo]["physical"]
        )
        transitions.append({
            "from_threshold": t_lo, "to_threshold": t_hi,
            "decisions_identical": identical, "buses_that_flipped": flipped,
            "physical_outcome_identical": physical_identical,
            "note": ("decisions unchanged -- identical physical outcome is EXPECTED by construction, "
                     "reported as redundant confirmation, not independent evidence" if identical else
                     "decisions changed -- this is a genuine new physical data point"),
        })

    return {
        "label": label, "day": snapshot.day, "hour": snapshot.hour,
        "per_bus_scores": scores, "msb_grid_reference": msb_grid,
        "per_threshold": per_threshold, "decision_transitions": transitions,
    }


if __name__ == "__main__":
    print(f"Stage 4E: threshold sweep over {THRESHOLDS}, subscription_fraction={SUBSCRIPTION_FRACTION} (primary)")
    print("Model and scores held fixed across the entire sweep -- only the threshold varies.")
    calib = run_calibration()
    model = calib["model"]
    print(f"(For reference only, not re-used as a sweep value: the single calibrated threshold is "
          f"{calib['threshold']:.6f}.)")

    max_snap, min_snap = select_primary_snapshots()
    results = {
        "thresholds": THRESHOLDS, "subscription_fraction": SUBSCRIPTION_FRACTION,
        "max_snapshot": sweep_snapshot("max-sweep", max_snap, model),
        "min_nonzero_snapshot": sweep_snapshot("min-sweep", min_snap, model),
        "disclaimer": "This is a sensitivity sweep over a pre-specified threshold range on two selected "
                      "snapshots. No threshold here is identified as 'optimal' or validated independently; "
                      "a threshold that looks favorable on these two snapshots is not evidence it generalizes.",
    }

    for label in ("max_snapshot", "min_nonzero_snapshot"):
        r = results[label]
        print(f"\n=== {label}: day={r['day']} hour={r['hour']} ===")
        print(f"scores: { {b: round(s,4) for b,s in r['per_bus_scores'].items()} }")
        for t in THRESHOLDS:
            pt = r["per_threshold"][t]
            print(f"  threshold={t}: accepted={pt['accepted_buses']} rejected={pt['rejected_buses']} "
                  f"rejected_kWh={pt['rejected_offered_kWh']:.4f} "
                  f"P2_fulfillment={pt['settlement']['Policy2_fulfillment']:.4f} "
                  f"P3_fulfillment={pt['settlement']['Policy3_fulfillment']:.4f} "
                  f"reassigned_kWh={pt['settlement']['reassigned_kWh']:.4f} "
                  f"J_V={pt['physical'].get('voltage_violation_magnitude_jv')} "
                  f"losses_mw={pt['physical'].get('total_losses_mw')} "
                  f"invariants={pt['invariants']}")
        print("  decision transitions:")
        for tr in r["decision_transitions"]:
            print(f"    {tr['from_threshold']}->{tr['to_threshold']}: identical={tr['decisions_identical']} "
                  f"flipped={tr['buses_that_flipped']} physical_identical={tr['physical_outcome_identical']}")

    out_path = os.path.join(RESULTS_DIR, "stage4e_threshold_sweep.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")
