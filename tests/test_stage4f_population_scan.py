"""
Stage 4F acceptance tests: full-population robustness scan
(experiments/stage4f_population_scan_experiment.py). Plain
assertion-based script, matching the existing Stage 1-4e convention.

Deliberately does NOT re-run the full 377-slot scan (that takes several
minutes; see experiments/stage4f_population_scan_experiment.py itself, run
once and saved to results/stage4f_population_scan.json). This file tests
the experiment's pure logic directly (population enumeration, threshold
boundary/discrimination logic, invariant enforcement including a mutation-
style negative control) on a small, fast, representative set of slots, and
separately checks structural/summary properties of the ALREADY-SAVED
output file -- it never re-derives the full scan's numbers from scratch.

Run from the project root: python -I tests/test_stage4f_population_scan.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import stage4f_population_scan_experiment as s4f_module
from stage4f_population_scan_experiment import (
    THRESHOLDS, decisions_at_threshold, group_decisions_by_set, is_discriminating,
    evaluate_slot, verify_known_snapshots, summarize, compute_decision_block, InvariantViolation,
)
from src.snapshot_selection import generate_evaluation_trajectories, aggregate_offered_by_slot
from src.reliability_gate import run_calibration
from src.p2p_allocation import ELIGIBLE_SELLER_BUSES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
STAGE4F_PATH = os.path.join(RESULTS_DIR, "stage4f_population_scan.json")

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
# 1. Population enumeration: size and deterministic ordering.
# ---------------------------------------------------------------------------
print("=== 1. Population enumeration ===")
trajectories = generate_evaluation_trajectories()
slots = aggregate_offered_by_slot(trajectories)
check("population has exactly 377 slots (29 days x 13 daylight hours, day>=1)", len(slots) == 377, str(len(slots)))
check("population is ordered (day ascending, hour ascending)",
      slots == sorted(slots, key=lambda s: (s[0], s[1])))
check("no day-0 slot is present", all(day >= 1 for day, hour, agg in slots))

slots_repeat = aggregate_offered_by_slot(generate_evaluation_trajectories())
check("re-running population enumeration is byte-identical (deterministic, no new randomness)",
      slots == slots_repeat)


# ---------------------------------------------------------------------------
# 2. Threshold boundary and discrimination logic (hand-crafted, fast).
# ---------------------------------------------------------------------------
print("\n=== 2. Threshold boundary and discrimination logic ===")
boundary_scores = {3: 0.3, 4: 0.7, 5: 0.6999999, 6: 0.29999999}
d = decisions_at_threshold(boundary_scores, 0.3)
check("score exactly equal to threshold is accepted (score >= threshold)", d[3] is True)
check("score just below threshold is rejected", d[6] is False)

check("a score exactly at 0.3 (lower sweep bound) alone DOES make a slot discriminating "
      "(it is in D(0.3) via >= but not in D(0.7))",
      is_discriminating({3: 0.3}) is True)
check("a score exactly at 0.7 (upper sweep bound) alone does NOT make a slot discriminating "
      "(it's in both D(0.3) and D(0.7))",
      is_discriminating({3: 0.7}) is False)
check("a score of 0.6999999 (just under the upper bound) DOES discriminate",
      is_discriminating({3: 0.6999999}) is True)
check("a score of 0.29999999 (just under the lower bound) does NOT discriminate on its own "
      "(absent from both D(0.3) and D(0.7))",
      is_discriminating({3: 0.29999999}) is False)
check("a score far above the whole swept range does not discriminate",
      is_discriminating({3: 0.95}) is False)
check("a score far below the whole swept range does not discriminate",
      is_discriminating({3: 0.01}) is False)

groups = group_decisions_by_set({3: 0.95, 4: 0.5, 5: 0.01}, THRESHOLDS)
# Grouping is by the resulting ACCEPTED-BUS-SET, not per-bus: bus 5 (always
# rejected) never appears in any accepted tuple and so does not create a
# group of its own. Exactly 2 distinct accepted-sets result here: {3,4} for
# thresholds <= 0.5 (bus 4's score of 0.5 still qualifies via >=), and {3}
# for thresholds > 0.5 (0.6, 0.7).
check("group_decisions_by_set produces exactly 2 distinct accepted-bus-set groups here -- "
      "bus 4 (score=0.5) is in the accepted set for thresholds 0.3-0.5 and drops out at 0.6-0.7; "
      "bus 5 (always rejected) never appears in any group, so it does not add a 3rd group",
      groups == {(3, 4): [0.3, 0.4, 0.5], (3,): [0.6, 0.7]}, str(groups))
check("every threshold is assigned to exactly one group (partition, not overlap)",
      sorted(t for members in groups.values() for t in members) == sorted(THRESHOLDS))


# ---------------------------------------------------------------------------
# 3. Invariant enforcement: positive case (real data) and a mutation-style
#    negative control, proving the check is not vacuous.
# ---------------------------------------------------------------------------
print("\n=== 3. Invariant enforcement ===")
calib = run_calibration()
model, cal_threshold = calib["model"], calib["threshold"]

representative_offers = {b: 2.0 for b in ELIGIBLE_SELLER_BUSES}
representative_scores = {3: 0.9, 4: 0.9, 5: 0.1, 6: 0.9, 8: 0.1, 9: 0.1, 10: 0.9, 11: 0.1}
block = compute_decision_block(representative_offers, representative_scores, 0.5, "unit-test-slot")
check("compute_decision_block succeeds (no invariant violation) on a well-formed real-shaped input",
      block["invariants"]["p0_decisions_equal_p2_decisions"]
      and block["invariants"]["p2_ledger_equal_p3_ledger"]
      and block["invariants"]["injections_msb_equal_policy0"]
      and block["invariants"]["grid_metrics_policy2_equal_policy3"])

_original_policy_0 = s4f_module.policy_0_no_curtailment_control


def _broken_policy_0(seller_offers, scores, threshold, snapshot_id, subscription_fraction=1.0):
    """Negative control: deliberately returns a decision for bus 3 that
    does NOT match what policy_2_reliability_gated will independently
    compute for the SAME real `scores` dict, to prove
    compute_decision_block's invariant check actually inspects its inputs
    rather than always passing. GatingDecision's own __post_init__ enforces
    accepted == (score >= threshold) internally (a defensive check this
    mutation discovered and must respect) -- so instead of constructing an
    internally-inconsistent object, this substitutes a DIFFERENT,
    internally-consistent score/decision for bus 3 (0.1 / rejected) in
    place of its real one, which is still enough to make
    sorted(p0_decisions) != sorted(p2_decisions) once Policy 2 computes its
    own decision from the real, unmodified `scores` dict."""
    records, decisions = _original_policy_0(seller_offers, scores, threshold, snapshot_id, subscription_fraction)
    from src.p2p_allocation import GatingDecision
    substituted = []
    for d in decisions:
        if d.seller_bus == 3:
            substituted.append(GatingDecision(seller_bus=3, score=0.1, threshold=d.threshold, accepted=False))
        else:
            substituted.append(d)
    return records, substituted


s4f_module.policy_0_no_curtailment_control = _broken_policy_0
try:
    expect_error(
        "compute_decision_block raises InvariantViolation when Policy0/Policy2 decisions are "
        "deliberately made to disagree (mutation-style negative control -- proves the check is live)",
        lambda: compute_decision_block(representative_offers, representative_scores, 0.5, "mutation-test-slot"),
        InvariantViolation,
    )
finally:
    s4f_module.policy_0_no_curtailment_control = _original_policy_0

check("the monkeypatch was restored", s4f_module.policy_0_no_curtailment_control is _original_policy_0)
# Confirm restoration actually works (not just that the reference is restored)
block_after_restore = compute_decision_block(representative_offers, representative_scores, 0.5, "post-restore-slot")
check("after restoring the real function, compute_decision_block succeeds again",
      block_after_restore["invariants"]["p0_decisions_equal_p2_decisions"])


# ---------------------------------------------------------------------------
# 4. Cross-stage checks: both known Stage 4A/4E snapshots, via real
#    evaluate_slot() + verify_known_snapshots() (not a reimplementation).
# ---------------------------------------------------------------------------
print("\n=== 4. Cross-stage checks (both known snapshots) ===")
known_slots = [s for s in slots if (s[0], s[1]) in ((8, 17), (15, 9))]
check("both known (day, hour) pairs are present in the enumerated population", len(known_slots) == 2)

slot_results = {}
for day, hour, agg in known_slots:
    slot_results[(day, hour)] = evaluate_slot(day, hour, agg, trajectories, model, cal_threshold)

reproduction = verify_known_snapshots(slot_results)
for label, info in reproduction.items():
    check(f"{label}: scores reproduce the frozen Stage 4E result exactly", info["scores_match"])
    check(f"{label}: offers reproduce the frozen Stage 4A result exactly", info["offers_match"])
    check(f"{label}: decisions reproduce the frozen Stage 4C result exactly", info["decisions_match"])
    check(f"{label}: Policy2 grid metrics reproduce the frozen Stage 4C result exactly", info["grid_policy2_match"])

# Negative control: verify_known_snapshots must actually detect a real mismatch, not always pass.
tampered = dict(slot_results)
tampered_max = dict(slot_results[(8, 17)])
tampered_max["per_bus_scores"] = {b: 0.0 for b in tampered_max["per_bus_scores"]}
tampered[(8, 17)] = tampered_max
expect_error("verify_known_snapshots raises when scores are deliberately tampered with "
             "(mutation-style negative control)",
             lambda: verify_known_snapshots(tampered), InvariantViolation)


# ---------------------------------------------------------------------------
# 5. Accounting: fulfillment/unmet/reassigned fields are self-consistent
#    on a real evaluated slot (not just structurally present).
# ---------------------------------------------------------------------------
print("\n=== 5. Accounting ===")
max_result = slot_results[(8, 17)]
h = max_result["headline"]
check("unmet_kWh is reported for Policy0 and Policy2", set(h["unmet_kWh"].keys()) == {"Policy0", "Policy2"})
check("reassigned_kWh is a finite, non-negative float", h["reassigned_kWh"] == h["reassigned_kWh"] and h["reassigned_kWh"] >= 0.0)
check("Policy2 and Policy3 fulfillment rates are both reported", "Policy2" in h["fulfillment"] and "Policy3" in h["fulfillment"])
check("at 100% subscription, with Policy2==Policy3 ledger proven equal, reassigned_kWh is exactly 0.0 "
      "on this known snapshot (matches the Rev.4 Sec.5 no-op proof)", h["reassigned_kWh"] == 0.0)


# ---------------------------------------------------------------------------
# 6. Convergence reporting: structural presence on a real evaluated slot.
# ---------------------------------------------------------------------------
print("\n=== 6. Convergence reporting ===")
for policy, grid in h["physical"].items():
    check(f"headline {policy}: 'converged' is an explicit boolean field", isinstance(grid["converged"], bool))
    check(f"headline {policy}: converged is True on this known-good snapshot", grid["converged"] is True)


# ---------------------------------------------------------------------------
# 7. Saved full-scan output: structural/summary checks only (the full
#    377-slot computation itself is not re-run here).
# ---------------------------------------------------------------------------
print("\n=== 7. Saved Stage 4F output (structural checks) ===")
check("the saved Stage 4F output exists", os.path.exists(STAGE4F_PATH), STAGE4F_PATH)
if os.path.exists(STAGE4F_PATH):
    with open(STAGE4F_PATH) as f:
        saved = json.load(f)
    check("status is 'complete' (an interrupted run would not have written this file at all)",
          saved.get("status") == "complete")
    check("n_slots_evaluated equals n_slots_expected (no partial run)",
          saved.get("n_slots_evaluated") == saved.get("n_slots_expected"))
    check("n_slots_expected is exactly 377", saved.get("n_slots_expected") == 377)
    check("calibrated_threshold matches the frozen Stage 2/4C/4E value",
          abs(saved.get("calibrated_threshold", -1) - cal_threshold) < 1e-9)
    check("the full 'slots' list has exactly n_slots_expected entries",
          len(saved.get("slots", [])) == saved.get("n_slots_expected"))
    check("both known snapshots' reproduction report is present and all-True",
          all(v is True for entry in saved["known_snapshot_reproduction"].values()
              for k, v in entry.items() if k not in ("day", "hour")))
    check("summary reports a discrimination fraction strictly between 0 and 1 "
          "(neither 'always' nor 'never' discriminating across the full population)",
          0.0 < saved["summary"]["discrimination"]["fraction_discriminating_slots"] < 1.0,
          str(saved["summary"]["discrimination"]["fraction_discriminating_slots"]))
    check("summary reports zero convergence failures or explicitly lists them (never silently omitted)",
          "convergence_failures" in saved["summary"])
    check("the scope caveats explicitly state the time-slots-vs-independent-trajectories limitation",
          any("377 TIME SLOTS" in c for c in saved.get("scope_caveats", [])))

print(f"\n{_checks_run} checks run, all passed.")
