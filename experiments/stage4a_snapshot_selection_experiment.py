"""
Stage 4a: runs deterministic snapshot selection and saves the result.

Does not touch pandapower, policies, or settlement -- purely the
generation-only selection step, per P2P_ALLOCATION_MODEL_SPEC.md (Rev. 4)
Sec. 6(b) and the Stage 4 plan's day-0 exclusion refinement.

Run from the project root: python experiments/stage4a_snapshot_selection_experiment.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.snapshot_selection import select_primary_snapshots
from src.p2p_allocation import BUS_ARCHETYPE_ASSIGNMENT

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _serialize(snapshot) -> dict:
    return {
        "day": snapshot.day,
        "hour": snapshot.hour,
        "aggregate_offered_kWh": snapshot.aggregate_offered_kWh,
        "per_bus_offers_kWh": snapshot.per_bus_offers_kWh,
        "per_bus_archetype": {bus: BUS_ARCHETYPE_ASSIGNMENT[bus] for bus in snapshot.per_bus_offers_kWh},
        "per_bus_feature_records": {
            bus: (None if rec is None else {
                "day": rec.day, "accuracy": rec.accuracy, "timeliness": rec.timeliness,
                "cancellation_rate": rec.cancellation_rate, "dispute_rate": rec.dispute_rate,
                "label": rec.label,
            })
            for bus, rec in snapshot.per_bus_feature_records.items()
        },
    }


if __name__ == "__main__":
    max_snapshot, min_snapshot = select_primary_snapshots()

    print("=== Stage 4a: primary snapshot selection ===")
    print("Selection rule: among (day>=1, hour) slots across the 8 eligible buses' full 30-day "
          "evaluation trajectories (bus_seed = 50000+bus_index), select max and min-nonzero "
          "aggregate offered energy. Day 0 excluded (no prior-day history for the gate).")
    print()
    print(f"MAX snapshot:  day={max_snapshot.day}, hour={max_snapshot.hour}, "
          f"aggregate_offered_kWh={max_snapshot.aggregate_offered_kWh:.4f}")
    print(f"  per-bus offers: {max_snapshot.per_bus_offers_kWh}")
    print()
    print(f"MIN-NONZERO snapshot:  day={min_snapshot.day}, hour={min_snapshot.hour}, "
          f"aggregate_offered_kWh={min_snapshot.aggregate_offered_kWh:.4f}")
    print(f"  per-bus offers: {min_snapshot.per_bus_offers_kWh}")

    result = {
        "max_snapshot": _serialize(max_snapshot),
        "min_nonzero_snapshot": _serialize(min_snapshot),
        "note": "Generation-only selection; no policy/gating logic was run to produce this result. "
                "Day 0 excluded from candidates because the reliability gate requires prior-day history.",
    }
    out_path = os.path.join(RESULTS_DIR, "stage4a_snapshot_selection.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
