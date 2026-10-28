"""
Phase B, Stage 1: feeder validation only. No trading logic -- confirms the
documented CIGRE MV benchmark network (via pandapower) solves under its own
unmodified, published baseline conditions before anything is built on top
of it.

Run from the project root: python experiments/grid_feeder_validation_experiment.py
"""
from __future__ import annotations

import json
import os
import sys

import pandapower

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.grid_simulation import build_cigre_mv_baseline, run_power_flow, VM_PU_MIN, VM_PU_MAX

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


if __name__ == "__main__":
    net = build_cigre_mv_baseline(with_der="pv_wind")
    result = run_power_flow(net)
    result["pandapower_version"] = pandapower.__version__
    result["network"] = "cigre_network_mv(with_der='pv_wind')"
    result["voltage_limit_assumption"] = (
        f"+/-5% ({VM_PU_MIN}-{VM_PU_MAX} p.u.), not provided by the network object -- "
        f"a stated assumption, not a published CIGRE limit"
    )

    print(json.dumps(result, indent=2))

    if not result["converged"]:
        print("\nPOWER FLOW DID NOT CONVERGE -- stopping here. Fix before any further Phase B work.")
    else:
        print(f"\nConverged. Voltage range [{result['vm_pu_min']:.4f}, {result['vm_pu_max']:.4f}] p.u. "
              f"against the assumed [{VM_PU_MIN}, {VM_PU_MAX}] band: "
              f"{result['voltage_violations_under']} under, {result['voltage_violations_over']} over.")
        print(f"Line loading: {result['line_loading_pct_min']:.1f}-{result['line_loading_pct_max']:.1f}% "
              f"({result['line_overload_count']} over 100%).")
        print(f"Trafo loading: {result['trafo_loading_pct_min']:.1f}-{result['trafo_loading_pct_max']:.1f}% "
              f"({result['trafo_overload_count']} over 100%).")
        if result["voltage_violations_under"] or result["voltage_violations_over"]:
            print("NOTE: the unmodified published baseline already has voltage points outside the assumed "
                  "+/-5% band under full nominal load -- this is a known characteristic of the CIGRE MV "
                  "benchmark operating near its design limits, not a bug introduced here. Any later comparison "
                  "must treat this baseline count as the reference, not zero.")

    out_path = os.path.join(RESULTS_DIR, "grid_feeder_baseline.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
