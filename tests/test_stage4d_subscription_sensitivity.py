"""
Stage 4D acceptance tests: 50%-subscription sensitivity
(experiments/stage4d_subscription_sensitivity_experiment.py). Plain
assertion-based script, matching the existing Stage 1-4c convention.

Run from the project root: python -I tests/test_stage4d_subscription_sensitivity.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

from stage4d_subscription_sensitivity_experiment import (
    floats_close, verify_h3_cross_stage_consistency, run_snapshot, SUBSCRIPTION_FRACTION, STAGE4C_PATH,
)
from src.snapshot_selection import select_primary_snapshots
from src.reliability_gate import run_calibration
from src.p2p_allocation import FLOAT_TOLERANCE

_checks_run = 0


def check(name: str, condition: bool, detail: str = ""):
    global _checks_run
    _checks_run += 1
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def expect_error(name: str, fn, expected_type):
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except expected_type:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of {expected_type.__name__}: {e}")


# ---------------------------------------------------------------------------
# 1. floats_close: the tolerance-aware comparison helper.
# ---------------------------------------------------------------------------
print("=== 1. floats_close ===")
check("identical floats are close", floats_close(1.0, 1.0))
check("floats differing by less than FLOAT_TOLERANCE are close", floats_close(1.0, 1.0 + FLOAT_TOLERANCE / 2))
check("floats differing by more than FLOAT_TOLERANCE are NOT close", not floats_close(1.0, 1.1))
check("None == None is close", floats_close(None, None))
check("None vs a number is NOT close", not floats_close(None, 1.0))
check("bool fields use exact equality, not numeric tolerance", floats_close(True, True) and not floats_close(True, False))
check("non-numeric fields (strings) use exact equality", floats_close("x", "x") and not floats_close("x", "y"))


# ---------------------------------------------------------------------------
# 2. verify_h3_cross_stage_consistency: fails loudly, never silently skips.
# ---------------------------------------------------------------------------
print("\n=== 2. H3 cross-stage consistency: loud failure modes ===")
check("the real Stage 4C reference file exists (required for H3 to run at all)",
      os.path.exists(STAGE4C_PATH), STAGE4C_PATH)

expect_error("verify_h3_cross_stage_consistency raises KeyError for a missing snapshot key",
             lambda: verify_h3_cross_stage_consistency("nonexistent_snapshot_key", 8, 17, {}),
             KeyError)
expect_error("verify_h3_cross_stage_consistency raises ValueError for a mismatched (day, hour)",
             lambda: verify_h3_cross_stage_consistency("max_snapshot", 999, 999, {}),
             ValueError)

with open(STAGE4C_PATH) as f:
    stage4c_real = json.load(f)
real_day, real_hour = stage4c_real["max_snapshot"]["day"], stage4c_real["max_snapshot"]["hour"]
real_policy2_grid = stage4c_real["max_snapshot"]["grid"]["Policy2"]
mismatches_identical = verify_h3_cross_stage_consistency("max_snapshot", real_day, real_hour, real_policy2_grid)
check("comparing Stage 4C's own Policy2 grid against itself yields zero mismatches",
      mismatches_identical == {}, str(mismatches_identical))

perturbed_grid = dict(real_policy2_grid)
perturbed_grid["vm_pu_min"] = perturbed_grid["vm_pu_min"] + 0.01  # well outside tolerance
mismatches_perturbed = verify_h3_cross_stage_consistency("max_snapshot", real_day, real_hour, perturbed_grid)
check("a deliberately perturbed field is correctly flagged as a mismatch",
      "vm_pu_min" in mismatches_perturbed, str(mismatches_perturbed))


# ---------------------------------------------------------------------------
# 3. Full integration: run_snapshot on both real snapshots.
# ---------------------------------------------------------------------------
print("\n=== 3. Full integration (real snapshots, real calibrated gate) ===")
calib = run_calibration()
model, threshold = calib["model"], calib["threshold"]
max_snap, min_snap = select_primary_snapshots()

results = {
    "max_snapshot": run_snapshot("test-max", "max_snapshot", max_snap, model, threshold),
    "min_nonzero_snapshot": run_snapshot("test-min", "min_nonzero_snapshot", min_snap, model, threshold),
}

for label, r in results.items():
    inv = r["invariants"]
    check(f"{label}: MSB == Policy0 injections", inv["injections_msb_equal_policy0"])
    check(f"{label}: Policy2 == Policy3 injections", inv["injections_policy2_equal_policy3"])
    check(f"{label}: Policy2 == Policy3 grid metrics", inv["grid_metrics_policy2_equal_policy3"])
    check(f"{label}: Policy0 decisions == Policy2 decisions", inv["p0_decisions_equal_p2_decisions"])
    check(f"{label}: Policy2 decisions == Policy3 decisions", inv["p2_decisions_equal_p3_decisions"])
    check(f"{label}: H1 holds (Policy3 fulfillment >= Policy2 fulfillment)", inv["h1_policy3_fulfillment_ge_policy2"])
    check(f"{label}: Policy2/Policy3 share the same fulfillment-rate denominator",
          inv["policy2_policy3_share_same_denominator"])
    check(f"{label}: H3 holds (Policy2 grid at 50% == Policy2 grid at 100%, Stage 4C)",
          inv["h3_holds"], str(inv["h3_cross_stage_mismatches"]))


# ---------------------------------------------------------------------------
# 4. Fulfillment accounting: measured, not forced -- and the accounting
#    identity (denominator counts each request once) holds.
# ---------------------------------------------------------------------------
print("\n=== 4. Fulfillment accounting ===")
for label, r in results.items():
    f = r["fulfillment"]
    check(f"{label}: Policy3 fulfillment rate is reported (not None) for this scenario",
          f["Policy3"] is not None)
    check(f"{label}: Policy3_minus_Policy2_delta is the actual arithmetic difference",
          abs(f["Policy3_minus_Policy2_delta"] - (f["Policy3"] - f["Policy2"])) < 1e-9)
    check(f"{label}: total_reassigned_kWh and n_reassignment_records are consistent "
          f"(zero reassigned kWh implies zero reassignment records, and vice versa)",
          (f["total_reassigned_kWh"] == 0.0) == (f["n_reassignment_records"] == 0))
    # H1 is a lower bound, not a forced positive result -- check the bound,
    # not a specific sign, and report what was actually measured.
    check(f"{label}: the measured delta respects the H1 lower bound (>= 0, within tolerance)",
          f["Policy3_minus_Policy2_delta"] >= -1e-9, str(f["Policy3_minus_Policy2_delta"]))

# At least one of the two real snapshots is expected (not required) to show
# actual reassignment activity, since both have real spare capacity and
# real rejected buyers in this calibrated run -- reported as an observation
# about this specific pair of snapshots, not a general guarantee.
any_reassignment_occurred = any(r["fulfillment"]["n_reassignment_records"] > 0 for r in results.values())
check("at least one of the two real snapshots shows nonzero reassignment activity at 50% subscription "
      "(an observation about this specific run, not a general guarantee)",
      any_reassignment_occurred)


# ---------------------------------------------------------------------------
# 5. Capacity and convergence, reusing Stage 4B's guards with new data.
# ---------------------------------------------------------------------------
print("\n=== 5. Capacity and convergence ===")
for label, r in results.items():
    for policy in ("MSB", "Policy0", "Policy2", "Policy3"):
        check(f"{label}/{policy}: power flow converged", r["grid"][policy]["converged"] is True)
    for policy, inj in r["injections_mw"].items():
        for bus, mw in inj.items():
            check(f"{label}/{policy}: bus {bus} injection is finite and non-negative",
                  mw == mw and mw >= 0.0)  # mw==mw is False for NaN

print(f"\n{_checks_run} checks run, all passed.")
