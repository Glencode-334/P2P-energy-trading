"""
Stage 4E acceptance tests: threshold sensitivity sweep
(experiments/stage4e_threshold_sweep_experiment.py). Plain
assertion-based script, matching the existing Stage 1-4d convention.

Run from the project root: python -I tests/test_stage4e_threshold_sweep.py
"""
from __future__ import annotations

import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import stage4e_threshold_sweep_experiment as s4e_module
from stage4e_threshold_sweep_experiment import (
    THRESHOLDS, decisions_at_threshold, sweep_snapshot, SUBSCRIPTION_FRACTION,
)
from src.snapshot_selection import select_primary_snapshots
from src.reliability_gate import run_calibration
from src.p2p_allocation import FLOAT_TOLERANCE
from src.grid_dispatch import build_dispatched_network
from src.grid_simulation import run_power_flow

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
STAGE4E_PATH = os.path.join(RESULTS_DIR, "stage4e_threshold_sweep.json")
STAGE4C_PATH = os.path.join(RESULTS_DIR, "stage4c_primary_comparison.json")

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


def verify_msb_matches_stage4c(label: str, stage4e_entry: dict, stage4c_data: dict) -> dict:
    """Cross-stage regression check: Stage 4E's MSB grid reference (computed
    once per snapshot, reused across the whole threshold sweep) must exactly
    match Stage 4C's MSB grid for the SAME (day, hour) snapshot -- both are
    the same model, the same snapshot, and the same subscription_fraction=1.0
    scenario, so any drift between them would be a real regression. Fails
    loudly (raises) on a missing snapshot key, a day/hour mismatch, or a
    missing required field -- never silently skips or returns an empty
    'all good' result for a case it did not actually check. Discrete fields
    use exact equality; floating-point fields use the project's established
    FLOAT_TOLERANCE (src.p2p_allocation), not a newly invented tolerance.
    BVB is never read or compared here -- Stage 4C's grid dict has no BVB
    entry, and this function does not look for one."""
    if label not in stage4c_data:
        raise KeyError(f"Stage 4C reference is missing snapshot key {label!r}")
    c_entry = stage4c_data[label]
    e_day, e_hour = stage4e_entry["day"], stage4e_entry["hour"]
    c_day, c_hour = c_entry["day"], c_entry["hour"]
    if (e_day, e_hour) != (c_day, c_hour):
        raise ValueError(
            f"{label}: Stage 4E snapshot (day={e_day}, hour={e_hour}) does not match "
            f"Stage 4C snapshot (day={c_day}, hour={c_hour})"
        )
    e_msb = stage4e_entry["msb_grid_reference"]
    c_msb = c_entry["grid"]["MSB"]
    required_fields = [
        "converged", "vm_pu_min", "vm_pu_max", "vm_pu_mean",
        "voltage_violations_under", "voltage_violations_over",
        "voltage_violation_magnitude_jv", "total_losses_mw",
        "total_losses_kWh_per_hour", "total_load_mw", "total_sgen_mw",
    ]
    mismatches = {}
    for field in required_fields:
        if field not in e_msb:
            raise KeyError(f"{label}: Stage 4E MSB reference is missing required field {field!r}")
        if field not in c_msb:
            raise KeyError(f"{label}: Stage 4C MSB reference is missing required field {field!r}")
        e_val, c_val = e_msb[field], c_msb[field]
        if isinstance(e_val, bool) or isinstance(c_val, bool):
            if e_val != c_val:
                mismatches[field] = (e_val, c_val)
        elif isinstance(e_val, (int, float)) and isinstance(c_val, (int, float)):
            if abs(e_val - c_val) > FLOAT_TOLERANCE:
                mismatches[field] = (e_val, c_val)
        else:
            if e_val != c_val:
                mismatches[field] = (e_val, c_val)
    return mismatches


# ---------------------------------------------------------------------------
# 1. Threshold ordering.
# ---------------------------------------------------------------------------
print("=== 1. Threshold ordering ===")
check("THRESHOLDS is exactly the pre-specified set, in strictly ascending order",
      THRESHOLDS == sorted(THRESHOLDS) and THRESHOLDS == [0.3, 0.4, 0.5, 0.6, 0.7])


# ---------------------------------------------------------------------------
# 2. Deterministic decisions.
# ---------------------------------------------------------------------------
print("\n=== 2. Deterministic decisions ===")
hand_scores = {3: 0.9, 4: 0.5, 5: 0.1}
d1 = decisions_at_threshold(hand_scores, 0.5)
d2 = decisions_at_threshold(hand_scores, 0.5)
check("decisions_at_threshold is deterministic across repeated calls", d1 == d2)


# ---------------------------------------------------------------------------
# 3. Threshold boundary handling: score == threshold -> accept.
# ---------------------------------------------------------------------------
print("\n=== 3. Threshold boundary handling ===")
boundary_scores = {3: 0.5, 4: 0.499999999, 5: 0.500000001}
boundary_decisions = decisions_at_threshold(boundary_scores, 0.5)
check("score exactly equal to the threshold is ACCEPTED (score >= threshold)",
      boundary_decisions[3] is True, str(boundary_decisions))
check("score just below the threshold is rejected", boundary_decisions[4] is False)
check("score just above the threshold is accepted", boundary_decisions[5] is True)


# ---------------------------------------------------------------------------
# 4. Monotonicity: the accepted set can only shrink (or stay the same) as
#    the threshold increases -- a general property of score>=threshold,
#    verified directly rather than assumed, with hand-crafted scores
#    spanning the full swept range.
# ---------------------------------------------------------------------------
print("\n=== 4. Monotonicity across the swept range ===")
mono_scores = {3: 0.35, 4: 0.45, 5: 0.55, 6: 0.65, 8: 0.2, 9: 0.8}
accepted_sets = [set(b for b, a in decisions_at_threshold(mono_scores, t).items() if a) for t in THRESHOLDS]
for i in range(len(accepted_sets) - 1):
    check(f"accepted set at threshold={THRESHOLDS[i+1]} is a subset of the one at threshold={THRESHOLDS[i]} "
          f"(monotonically non-increasing as threshold rises)",
          accepted_sets[i + 1] <= accepted_sets[i], f"{accepted_sets[i]} -> {accepted_sets[i+1]}")
# With these specific hand-crafted scores, confirm at least one real transition occurs
# (unlike the real evaluation snapshots, which happen to show none across this range).
check("the hand-crafted example shows at least one real transition across {0.3..0.7} "
      "(demonstrating the sweep logic detects change when it exists)",
      len(set.union(*accepted_sets)) != len(set.intersection(*accepted_sets)))


# ---------------------------------------------------------------------------
# 5. Settlement/physical separation -- structural check.
# ---------------------------------------------------------------------------
print("\n=== 5. Settlement/physical separation ===")
calib = run_calibration()
model = calib["model"]
max_snap, min_snap = select_primary_snapshots()
max_result = sweep_snapshot("test-max-sweep", max_snap, model)
min_result = sweep_snapshot("test-min-sweep", min_snap, model)

for label, result in (("max", max_result), ("min", min_result)):
    for t in THRESHOLDS:
        pt = result["per_threshold"][t]
        check(f"{label}@{t}: 'settlement' and 'physical' are separate keys with no overlap",
              set(pt["settlement"].keys()).isdisjoint(set(pt["physical"].keys())))
        check(f"{label}@{t}: settlement contains fulfillment/unmet fields, not grid fields",
              "Policy2_fulfillment" in pt["settlement"] and "voltage_violation_magnitude_jv" not in pt["settlement"])
        check(f"{label}@{t}: physical contains grid fields, not fulfillment fields",
              "voltage_violation_magnitude_jv" in pt["physical"] and "Policy2_fulfillment" not in pt["physical"])


# ---------------------------------------------------------------------------
# 6. Full integration: invariants hold at every threshold, both snapshots,
#    and decision-transition analysis is internally consistent.
# ---------------------------------------------------------------------------
print("\n=== 6. Full integration ===")
for label, result in (("max", max_result), ("min", min_result)):
    for t in THRESHOLDS:
        inv = result["per_threshold"][t]["invariants"]
        check(f"{label}@{t}: Policy0 decisions == Policy2 decisions", inv["p0_decisions_equal_p2_decisions"])
        check(f"{label}@{t}: Policy2 ledger == Policy3 ledger (100% subscription no-op, re-verified at this threshold)",
              inv["p2_ledger_equal_p3_ledger"])
        check(f"{label}@{t}: Policy2 grid metrics == Policy3 grid metrics", inv["grid_metrics_policy2_equal_policy3"])

    for tr in result["decision_transitions"]:
        if tr["decisions_identical"]:
            check(f"{label}: {tr['from_threshold']}->{tr['to_threshold']}: identical decisions correctly "
                  f"produce identical physical outcomes (verified, not assumed)",
                  tr["physical_outcome_identical"])
            check(f"{label}: {tr['from_threshold']}->{tr['to_threshold']}: no buses flipped when decisions "
                  f"are reported identical", tr["buses_that_flipped"] == [])


# ---------------------------------------------------------------------------
# 7. No threshold is claimed optimal; disclaimer present.
# ---------------------------------------------------------------------------
print("\n=== 7. No optimality claim ===")
check("the saved Stage 4E output exists", os.path.exists(STAGE4E_PATH))
if os.path.exists(STAGE4E_PATH):
    with open(STAGE4E_PATH) as f:
        saved = json.load(f)
    check("the saved output's disclaimer explicitly states no threshold is identified as optimal",
          "optimal" in saved.get("disclaimer", "").lower() and "not" in saved.get("disclaimer", "").lower())


# ---------------------------------------------------------------------------
# 8. Cross-stage regression: Stage 4E's MSB grid reference must match
#    Stage 4C's MSB grid for the SAME (day, hour) snapshot. Unlike Stage 4D's
#    H3 check, no such cross-stage guard previously existed for Stage 4E --
#    this closes that gap. Matches by explicit day/hour identifiers, fails
#    loudly on a missing snapshot/field or a day/hour mismatch, uses exact
#    equality for discrete fields and FLOAT_TOLERANCE for floats, and never
#    touches BVB (Stage 4C's grid dict has no BVB entry to compare against).
# ---------------------------------------------------------------------------
print("\n=== 8. Cross-stage regression: Stage 4E MSB vs Stage 4C MSB ===")
check("the Stage 4C reference file exists (required for this cross-stage check to run at all)",
      os.path.exists(STAGE4C_PATH), STAGE4C_PATH)

with open(STAGE4C_PATH) as f:
    stage4c_saved = json.load(f)

check("neither the Stage 4E nor the Stage 4C saved JSON exposes a 'BVB' key at the snapshot level "
      "(confirms there is nothing for this check to, or for any other check to, compare BVB against)",
      "BVB" not in saved["max_snapshot"] and "BVB" not in stage4c_saved["max_snapshot"]
      and "BVB" not in stage4c_saved["max_snapshot"].get("grid", {}))

for label in ("max_snapshot", "min_nonzero_snapshot"):
    mismatches = verify_msb_matches_stage4c(label, saved[label], stage4c_saved)
    check(f"{label}: Stage 4E's MSB grid reference matches Stage 4C's MSB grid exactly "
          f"(same model, same snapshot, same subscription_fraction=1.0)",
          mismatches == {}, str(mismatches))

expect_error("verify_msb_matches_stage4c raises KeyError for a missing snapshot key",
             lambda: verify_msb_matches_stage4c("nonexistent_snapshot_key", saved["max_snapshot"], stage4c_saved),
             KeyError)

mismatched_day_entry = dict(saved["max_snapshot"])
mismatched_day_entry["day"] = 999
mismatched_day_entry["hour"] = 999
expect_error("verify_msb_matches_stage4c raises ValueError for a mismatched (day, hour)",
             lambda: verify_msb_matches_stage4c("max_snapshot", mismatched_day_entry, stage4c_saved),
             ValueError)

self_mismatches = verify_msb_matches_stage4c("max_snapshot", stage4c_saved["max_snapshot"] | {
    "day": stage4c_saved["max_snapshot"]["day"], "hour": stage4c_saved["max_snapshot"]["hour"],
    "msb_grid_reference": stage4c_saved["max_snapshot"]["grid"]["MSB"],
}, stage4c_saved)
check("comparing Stage 4C's own MSB grid against itself yields zero mismatches (sanity check on the "
      "comparison logic itself)", self_mismatches == {}, str(self_mismatches))

perturbed_entry = dict(saved["max_snapshot"])
perturbed_msb = dict(perturbed_entry["msb_grid_reference"])
perturbed_msb["vm_pu_min"] = perturbed_msb["vm_pu_min"] + 0.01  # well outside FLOAT_TOLERANCE
perturbed_entry["msb_grid_reference"] = perturbed_msb
mismatches_perturbed = verify_msb_matches_stage4c("max_snapshot", perturbed_entry, stage4c_saved)
check("a deliberately perturbed field is correctly flagged as a mismatch, not silently passed",
      "vm_pu_min" in mismatches_perturbed, str(mismatches_perturbed))


# ---------------------------------------------------------------------------
# 9. policy2_equals_msb_grid: verify its documented None behavior on the real
#    data (both real snapshots reject at least one bus at every swept
#    threshold, so this invariant's equality branch is never reached there),
#    and separately exercise the equality branch itself in a controlled case
#    that matches the invariant's own stated semantics (per sweep_snapshot's
#    comment: "if not rejected_buses" -- i.e. nobody was rejected, so Policy 2
#    curtails nothing and must dispatch identically to MSB). The controlled
#    case uses threshold=0.0 on the REAL max-snapshot scores (every real
#    score is a probability in (0, 1), so score >= 0.0 is true for all eight
#    buses) -- no model recalibration, no change to the swept THRESHOLDS list,
#    and no invented meaning for the invariant: it is the exact formula
#    sweep_snapshot already uses, evaluated on a threshold outside the swept
#    set purely to force the documented precondition.
# ---------------------------------------------------------------------------
print("\n=== 9. policy2_equals_msb_grid: None behavior and controlled equality branch ===")
for label, result in (("max", max_result), ("min", min_result)):
    for t in THRESHOLDS:
        pt = result["per_threshold"][t]
        rejected = pt["rejected_buses"]
        inv_value = pt["invariants"]["policy2_equals_msb_grid"]
        check(f"{label}@{t}: rejected_buses is non-empty on this real snapshot ({rejected}), so "
              f"policy2_equals_msb_grid's precondition ('if not rejected_buses') is false",
              len(rejected) > 0)
        check(f"{label}@{t}: policy2_equals_msb_grid is None whenever rejected_buses is non-empty "
              f"(its documented behavior when the equality comparison does not apply)",
              inv_value is None, f"rejected={rejected} invariant={inv_value}")

calib_for_control = run_calibration()
control_model = calib_for_control["model"]
control_max_snap, _ = select_primary_snapshots()
control_offers = control_max_snap.per_bus_offers_kWh
control_scores = {
    bus: s4e_module.score_seller(control_model, control_max_snap.per_bus_feature_records[bus])
    for bus in control_offers
}
control_decisions = decisions_at_threshold(control_scores, 0.0)
control_rejected = sorted(b for b, accepted in control_decisions.items() if not accepted)
check("controlled case: threshold=0.0 on real scores rejects nobody (precondition for the "
      "equality branch is met)", control_rejected == [])

control_msb_net = build_dispatched_network(control_offers, None)
control_msb_grid = run_power_flow(control_msb_net)
control_p2_net = build_dispatched_network(control_offers, control_decisions)
control_p2_grid = run_power_flow(control_p2_net)
control_invariant = (
    all(control_p2_grid.get(k) == control_msb_grid.get(k) for k in control_p2_grid)
    if not control_rejected else None
)
check("controlled case: with nobody rejected, policy2_equals_msb_grid's equality branch "
      "(not the None branch) evaluates, and it is True -- accepting everyone means Policy 2 "
      "curtails nothing, so its physical dispatch is identical to MSB's by the same dispatch rule",
      control_invariant is True, f"control_invariant={control_invariant!r}")


# ---------------------------------------------------------------------------
# 10. Exercise the actual sweep_snapshot() decision_transitions path (not a
#     reimplementation of it) with controlled scores that produce a genuine
#     adjacent-threshold transition at every step -- unlike the real
#     snapshots, where no transition ever occurs across {0.3..0.7}. Achieved
#     by monkeypatching stage4e_threshold_sweep_experiment.score_seller
#     (restored immediately after) so sweep_snapshot's real policy, dispatch,
#     and power-flow code runs unmodified on hand-picked scores. No source
#     file is changed; no saved result is touched.
# ---------------------------------------------------------------------------
print("\n=== 10. Controlled decision-transition exercise (real sweep_snapshot, synthetic scores) ===")
hand_scores = {3: 0.35, 4: 0.45, 5: 0.55, 6: 0.65, 8: 0.2, 9: 0.8, 10: 0.9, 11: 0.1}
synthetic_offers = dict(max_snap.per_bus_offers_kWh)  # real, capacity-valid offers; only the scores are synthetic
synthetic_feature_records = {bus: bus for bus in hand_scores}  # the "feature record" IS the bus id, for the stub below
synthetic_snapshot = types.SimpleNamespace(
    per_bus_offers_kWh=synthetic_offers, per_bus_feature_records=synthetic_feature_records,
    day=-1, hour=-1,  # clearly out-of-range sentinel values -- never mistakable for a real snapshot
)


def _stub_score_seller(_model, feature_record):
    return hand_scores[feature_record]


_original_score_seller = s4e_module.score_seller
s4e_module.score_seller = _stub_score_seller
try:
    transition_result = sweep_snapshot("synthetic-transition-test", synthetic_snapshot, None)
finally:
    s4e_module.score_seller = _original_score_seller

check("the monkeypatch was restored (subsequent real score_seller calls use the real function)",
      s4e_module.score_seller is _original_score_seller)
check("sweep_snapshot used the stubbed scores, not real model output",
      transition_result["per_bus_scores"] == {b: float(s) for b, s in hand_scores.items()},
      str(transition_result["per_bus_scores"]))

expected_accepted = {
    0.3: [3, 4, 5, 6, 9, 10], 0.4: [4, 5, 6, 9, 10], 0.5: [5, 6, 9, 10],
    0.6: [6, 9, 10], 0.7: [9, 10],
}
for t in THRESHOLDS:
    pt = transition_result["per_threshold"][t]
    check(f"controlled case @ t={t}: accepted buses match the hand-picked scores' expected set",
          pt["accepted_buses"] == expected_accepted[t], str(pt["accepted_buses"]))

transitions = transition_result["decision_transitions"]
expected_transitions = [
    (0.3, 0.4, [3]), (0.4, 0.5, [4]), (0.5, 0.6, [5]), (0.6, 0.7, [6]),
]
check("exactly 4 adjacent-threshold transitions are reported, in ascending order",
      [(tr["from_threshold"], tr["to_threshold"]) for tr in transitions]
      == [(lo, hi) for lo, hi, _ in expected_transitions])

for tr, (lo, hi, flipped_bus) in zip(transitions, expected_transitions):
    check(f"transition {lo}->{hi}: decisions_identical is correctly False (a real flip occurred)",
          tr["decisions_identical"] is False)
    check(f"transition {lo}->{hi}: exactly bus {flipped_bus} flipped (identity verified, not just count)",
          tr["buses_that_flipped"] == flipped_bus, str(tr["buses_that_flipped"]))
    check(f"transition {lo}->{hi}: physical outcome is correctly reported as NOT identical -- the "
          f"flipped bus's offer is nonzero, so curtailing/restoring it changes net injection",
          tr["physical_outcome_identical"] is False)
    check(f"transition {lo}->{hi}: outcome is classified as a genuine new physical data point, "
          f"not redundant confirmation (decisions did change here)",
          tr["note"] == "decisions changed -- this is a genuine new physical data point")

print(f"\n{_checks_run} checks run, all passed.")
