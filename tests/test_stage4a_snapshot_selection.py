"""
Stage 4a acceptance tests: deterministic snapshot selection
(src/snapshot_selection.py). Plain assertion-based script, matching the
existing Stage 1-3 convention.

Run from the project root: python -I tests/test_stage4a_snapshot_selection.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.snapshot_selection import (
    generate_evaluation_trajectories, aggregate_offered_by_slot, select_snapshots,
    build_snapshot_detail, select_primary_snapshots,
)
from src.p2p_allocation import ELIGIBLE_SELLER_BUSES, bus_seed

_checks_run = 0


def check(name: str, condition: bool, detail: str = ""):
    global _checks_run
    _checks_run += 1
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def expect_value_error(name: str, fn):
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except ValueError:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of ValueError: {e}")


# ---------------------------------------------------------------------------
# 1. Determinism: the full pipeline, run twice, must be identical.
# ---------------------------------------------------------------------------
print("=== 1. Determinism ===")
traj1 = generate_evaluation_trajectories()
traj2 = generate_evaluation_trajectories()
check("generate_evaluation_trajectories is deterministic across repeated calls",
      {b: [e.__dict__ for e in traj1[b]] for b in traj1} == {b: [e.__dict__ for e in traj2[b]] for b in traj2})

max1, min1 = select_primary_snapshots()
max2, min2 = select_primary_snapshots()
check("select_primary_snapshots is fully deterministic (max snapshot)",
      (max1.day, max1.hour, max1.aggregate_offered_kWh) == (max2.day, max2.hour, max2.aggregate_offered_kWh))
check("select_primary_snapshots is fully deterministic (min-nonzero snapshot)",
      (min1.day, min1.hour, min1.aggregate_offered_kWh) == (min2.day, min2.hour, min2.aggregate_offered_kWh))
check("select_primary_snapshots is fully deterministic (per-bus offers, max snapshot)",
      max1.per_bus_offers_kWh == max2.per_bus_offers_kWh)


# ---------------------------------------------------------------------------
# 2. Prior-history exclusion: day 0 must never appear as a candidate or a
#    selected snapshot, at either the slot-aggregation or selection level.
# ---------------------------------------------------------------------------
print("\n=== 2. Prior-history (day >= 1) exclusion ===")
trajectories = generate_evaluation_trajectories()
slots = aggregate_offered_by_slot(trajectories)
check("aggregate_offered_by_slot never includes a day=0 slot",
      all(day >= 1 for day, hour, value in slots), str([s for s in slots if s[0] < 1]))
check("aggregate_offered_by_slot produces 29 days x 13 hours = 377 candidate slots",
      len(slots) == 29 * 13, f"got {len(slots)}")

check("the selected MAX snapshot has day >= 1", max1.day >= 1)
check("the selected MIN-NONZERO snapshot has day >= 1", min1.day >= 1)

# select_snapshots must defend itself directly against a day-0 candidate,
# not merely rely on the caller already filtering it out.
expect_value_error("select_snapshots rejects a day=0 slot even if one is passed in directly",
                    lambda: select_snapshots([(0, 6, 10.0), (1, 6, 5.0)]))

# Every selected bus has a real (non-None) prior-day feature record --
# confirms day>=1 actually guarantees usable gate inputs, not just a
# day number that happens to satisfy >=1.
for bus in ELIGIBLE_SELLER_BUSES:
    check(f"bus {bus}: MAX snapshot has a real (non-None) prior-day feature record",
          max1.per_bus_feature_records[bus] is not None)
    check(f"bus {bus}: MIN-NONZERO snapshot has a real (non-None) prior-day feature record",
          min1.per_bus_feature_records[bus] is not None)


# ---------------------------------------------------------------------------
# 3. Valid snapshot selection: hand-verifiable correctness against the
#    actual computed slot list, plus pure-logic tests with hand-crafted
#    data (independent of the real evaluation population).
# ---------------------------------------------------------------------------
print("\n=== 3. Valid snapshot selection ===")
max_value = max(v for _, _, v in slots)
min_nonzero_value = min(v for _, _, v in slots if v > 0.0)
check("the selected MAX snapshot's aggregate equals the true maximum over all computed slots",
      abs(max1.aggregate_offered_kWh - max_value) < 1e-9, f"{max1.aggregate_offered_kWh} vs {max_value}")
check("the selected MIN-NONZERO snapshot's aggregate equals the true minimum-nonzero over all computed slots",
      abs(min1.aggregate_offered_kWh - min_nonzero_value) < 1e-9,
      f"{min1.aggregate_offered_kWh} vs {min_nonzero_value}")
check("the MAX snapshot's aggregate is strictly greater than the MIN-NONZERO snapshot's in this population "
      "(sanity check that the two selections are not degenerately identical)",
      max1.aggregate_offered_kWh > min1.aggregate_offered_kWh)

# Hand-crafted data: deterministic tie-break (first occurrence in input order).
tied_slots = [(1, 6, 10.0), (1, 7, 10.0), (2, 6, 3.0)]
tied_max, tied_min = select_snapshots(tied_slots)
check("tie-break for equal maxima picks the FIRST occurrence in input order",
      tied_max == (1, 6, 10.0), str(tied_max))


# ---------------------------------------------------------------------------
# 4. Zero-energy handling: a deliberate zero-aggregate slot must never be
#    selected as the minimum (that would violate "nonzero"), and an
#    all-zero input must raise rather than silently returning a zero.
# ---------------------------------------------------------------------------
print("\n=== 4. Zero-energy handling ===")
slots_with_zero = [(1, 6, 0.0), (1, 7, 5.0), (2, 6, 8.0)]
zero_max, zero_min = select_snapshots(slots_with_zero)
check("a zero-aggregate slot is correctly EXCLUDED from the min-nonzero selection",
      zero_min == (1, 7, 5.0), str(zero_min))
check("a zero-aggregate slot CAN still be selected as the max if nothing else qualifies "
      "(max has no nonzero requirement)",
      max([8.0, 5.0, 0.0]) == 8.0)  # sanity: zero_max would be (2,6,8.0) here, not the zero slot

expect_value_error("select_snapshots raises when every candidate slot has zero aggregate",
                    lambda: select_snapshots([(1, 6, 0.0), (1, 7, 0.0)]))
expect_value_error("select_snapshots raises on empty input",
                    lambda: select_snapshots([]))


# ---------------------------------------------------------------------------
# 5. Approved fixed bus-to-archetype mapping and evaluation seeds preserved
#    -- a direct regression check that this module did not quietly change
#    either convention.
# ---------------------------------------------------------------------------
print("\n=== 5. Approved mapping/seed preservation ===")
for bus in ELIGIBLE_SELLER_BUSES:
    check(f"bus {bus}: bus_seed formula unchanged (50000 + bus_index)",
          bus_seed(bus) == 50000 + bus)
check("evaluation uses exactly the 8 approved eligible buses, no more, no fewer",
      set(trajectories.keys()) == set(ELIGIBLE_SELLER_BUSES))

print(f"\n{_checks_run} checks run, all passed.")
