"""
Stage 1 acceptance tests for the P2P allocation layer
(P2P_ALLOCATION_MODEL_SPEC.md, Revision 4). Plain assertion-based script,
matching this project's existing convention (no test framework is used
anywhere else in src/ or experiments/, so none is introduced here).

Run from the project root: python -I tests/test_stage1_allocation.py

Covers exactly the Stage-1 scope: allocation-layer data structures and the
no-gating baseline (MSB) policy. Does not touch pandapower, reliability
gating, curtailment, reassignment, or threshold calibration -- those are
later stages.
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.trade_simulator import archetype_trades, ARCHETYPES
from src.p2p_allocation import (
    ELIGIBLE_SELLER_BUSES, BUS_ARCHETYPE_ASSIGNMENT, FLOAT_TOLERANCE,
    bus_seed, kwh_to_mw,
    SellerOffer, BuyerRequest, SettlementRecord,
    allocate_seller_capacity, no_gating_baseline_policy,
    fulfillment_rate, buyer_full_fulfillment_rate,
)

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BVB_PATH = os.path.join(PROJECT_ROOT, "results", "grid_feeder_baseline.json")
P2P_ALLOCATION_SRC_PATH = os.path.join(PROJECT_ROOT, "src", "p2p_allocation.py")

_checks_run = 0


def check(name: str, condition: bool, detail: str = ""):
    global _checks_run
    _checks_run += 1
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def expect_value_error(name: str, fn):
    """Calls fn() with no arguments and checks it raises ValueError. Fails
    (via `check`) if fn() returns normally or raises something else."""
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except ValueError:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of ValueError: {e}")


def expect_type_error(name: str, fn):
    """Calls fn() with no arguments and checks it raises TypeError
    specifically -- used for non-numeric inputs (str, None), which is a
    distinct contract from ValueError (numerically-typed but out-of-range
    values like NaN/inf/negative)."""
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except TypeError:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of TypeError: {e}")


# ---------------------------------------------------------------------------
# 1. Ledger identity: requested == credited + unmet, for every record
# ---------------------------------------------------------------------------
print("=== 1. Ledger identity ===")
records = no_gating_baseline_policy({3: 12.5, 8: 0.0, 11: 7.3}, snapshot_id="unit-test-1")
for r in records:
    check(f"ledger identity bus {r.seller_bus}",
          abs(r.requested_kWh - (r.credited_kWh + r.unmet_kWh)) <= FLOAT_TOLERANCE,
          f"requested={r.requested_kWh}, credited={r.credited_kWh}, unmet={r.unmet_kWh}")
# Also confirmed structurally: SettlementRecord.__post_init__ raises on violation --
# demonstrate that directly (defense in depth, not just an external check).
try:
    SettlementRecord(buyer_bus=3, seller_bus=3, requested_kWh=10.0, credited_kWh=4.0, unmet_kWh=4.0, snapshot_id="x")
    check("constructor rejects a broken ledger identity", False, "did not raise")
except ValueError:
    check("constructor rejects a broken ledger identity", True)


# ---------------------------------------------------------------------------
# 2. No over-crediting: sum(credited) <= offered, per seller
# ---------------------------------------------------------------------------
print("\n=== 2. No over-crediting ===")
for seller_bus, offered in [(3, 12.5), (8, 0.0), (11, 7.3)]:
    credited_sum = sum(r.credited_kWh for r in records if r.seller_bus == seller_bus)
    check(f"bus {seller_bus}: credited sum <= offered", credited_sum <= offered + FLOAT_TOLERANCE,
          f"credited_sum={credited_sum}, offered={offered}")

# Deliberately overloaded seller: 3 buyers, total requested > offered
over_requests = [
    BuyerRequest(buyer_bus=100, seller_bus=3, requested_kWh=10.0, snapshot_id="s"),
    BuyerRequest(buyer_bus=101, seller_bus=3, requested_kWh=10.0, snapshot_id="s"),
    BuyerRequest(buyer_bus=102, seller_bus=3, requested_kWh=10.0, snapshot_id="s"),
]
over_records = allocate_seller_capacity(3, offered_kWh=12.0, requests=over_requests)
check("overloaded seller: credited sum never exceeds offer",
      sum(r.credited_kWh for r in over_records) <= 12.0 + FLOAT_TOLERANCE,
      str(sum(r.credited_kWh for r in over_records)))


# ---------------------------------------------------------------------------
# 3. No silent discard / double-credit / energy creation
# ---------------------------------------------------------------------------
print("\n=== 3. No silent discard, double-credit, or energy creation ===")
# (a) every request produces exactly one settlement record -- none dropped
check("no request silently discarded", len(over_records) == len(over_requests),
      f"{len(over_records)} records for {len(over_requests)} requests")
# (b) total credited + total unmet == total requested (nothing created or lost)
total_req = sum(r.requested_kWh for r in over_records)
total_cred = sum(r.credited_kWh for r in over_records)
total_unmet = sum(r.unmet_kWh for r in over_records)
check("sum(requested) == sum(credited) + sum(unmet)",
      abs(total_req - (total_cred + total_unmet)) <= FLOAT_TOLERANCE,
      f"{total_req} vs {total_cred}+{total_unmet}")
# (c) idempotency: calling the policy twice on the same input produces identical results,
#     not accumulating state across calls (no energy "double counted" across runs)
run1 = no_gating_baseline_policy({3: 12.5, 11: 7.3}, snapshot_id="idempotency-check")
run2 = no_gating_baseline_policy({3: 12.5, 11: 7.3}, snapshot_id="idempotency-check")
check("policy is idempotent across repeated calls", run1 == run2, f"{run1} != {run2}")


# ---------------------------------------------------------------------------
# 4. WKA7 exclusion
# ---------------------------------------------------------------------------
print("\n=== 4. WKA7 exclusion ===")
check("WKA7 (bus 7) not in ELIGIBLE_SELLER_BUSES", 7 not in ELIGIBLE_SELLER_BUSES)
check("ELIGIBLE_SELLER_BUSES matches the approved 8-bus set",
      set(ELIGIBLE_SELLER_BUSES) == {3, 4, 5, 6, 8, 9, 10, 11})
try:
    no_gating_baseline_policy({7: 1.5}, snapshot_id="wka7-test")
    check("policy rejects WKA7 as a seller", False, "did not raise")
except ValueError:
    check("policy rejects WKA7 as a seller", True)

# Direct test of the lower-level primitive -- this is the bypass the prior
# audit found: no_gating_baseline_policy's own check cannot protect against
# code that calls allocate_seller_capacity directly, so the primitive must
# refuse WKA7 itself.
try:
    allocate_seller_capacity(7, 1.5, [BuyerRequest(buyer_bus=7, seller_bus=7, requested_kWh=1.5, snapshot_id="wka7-direct")])
    check("allocate_seller_capacity directly rejects WKA7 (bus 7)", False, "did not raise -- bypass still possible")
except ValueError:
    check("allocate_seller_capacity directly rejects WKA7 (bus 7)", True)


# ---------------------------------------------------------------------------
# 5. Units: kWh <-> MW conversion
# ---------------------------------------------------------------------------
print("\n=== 5. Unit conversion ===")
check("kwh_to_mw(1000) == 1.0 MW for a 1-hour snapshot", abs(kwh_to_mw(1000.0, hours=1.0) - 1.0) < 1e-12)
check("kwh_to_mw(30) == 0.03 MW (matches PV bus 5/6/8/9's rated 0.03 MW scale)",
      abs(kwh_to_mw(30.0, hours=1.0) - 0.03) < 1e-12)
check("kwh_to_mw halves correctly for a 2-hour interval",
      abs(kwh_to_mw(1000.0, hours=2.0) - 0.5) < 1e-12)


# ---------------------------------------------------------------------------
# 6. No unintended changes to the published benchmark's physical inputs;
#    BVB and MSB stay distinct (never asserted equal)
# ---------------------------------------------------------------------------
print("\n=== 6. BVB/MSB distinctness and no pandapower coupling ===")
with open(P2P_ALLOCATION_SRC_PATH, "r") as f:
    src_text = f.read()
check("src/p2p_allocation.py never imports pandapower (docstrings may still mention it by name)",
      "import pandapower" not in src_text and "from pandapower" not in src_text)
check("pandapower module is not loaded as a result of importing src.p2p_allocation",
      "pandapower" not in sys.modules)

with open(BVB_PATH, "r") as f:
    bvb = json.load(f)
bvb_total_load_mw = bvb["total_load_mw"]
bvb_total_sgen_mw = bvb["total_sgen_mw"]
print(f"  BVB (published, Stage 1 of grid validation): total_load_mw={bvb_total_load_mw}, "
      f"total_sgen_mw={bvb_total_sgen_mw}")

# An MSB run using a real archetype-driven snapshot (see worked example below)
# is expected to differ from BVB's sgen total -- this is NOT asserted to match,
# per spec Sec. 3/9.1. What IS checked: this module never computes or returns
# any load-side quantity at all -- load.p_mw is categorically untouched,
# because no function here accepts or produces a load value, only seller
# offers and settlement records.
_public_symbols = [n for n in dir(sys.modules["src.p2p_allocation"]) if not n.startswith("_")]
check("no function in this module accepts/returns a 'load' quantity",
      not any("load" in name.lower() for name in _public_symbols),
      f"found a load-related symbol among {_public_symbols}")
# (The actual BVB-vs-MSB non-equivalence claim is verified with real computed
# numbers near the end of this file, not here -- a prior version of this test
# asserted a hardcoded True at this point, which could not fail and verified
# nothing; removed rather than kept as decoration.)


# ---------------------------------------------------------------------------
# 7. Deterministic, hand-calculable scenarios
# ---------------------------------------------------------------------------
print("\n=== 7. Hand-calculable scenarios ===")

# 7a. Zero offer
zero_offer_records = no_gating_baseline_policy({3: 0.0}, snapshot_id="zero-offer")
r = zero_offer_records[0]
check("zero offer: requested=0, credited=0, unmet=0",
      r.requested_kWh == 0.0 and r.credited_kWh == 0.0 and r.unmet_kWh == 0.0, str(r))

# 7b. Zero request (hand-built, not via the 100%-subscription policy, to isolate the primitive)
zero_req_records = allocate_seller_capacity(3, offered_kWh=10.0,
                                              requests=[BuyerRequest(3, 3, 0.0, "zero-request")])
r = zero_req_records[0]
check("zero request against a positive offer: credited=0, unmet=0",
      r.credited_kWh == 0.0 and r.unmet_kWh == 0.0, str(r))

# 7c. Multiple buyers competing for limited seller capacity -- hand-calculated:
#     seller offers 10 kWh; buyer 1 requests 7, buyer 2 requests 8 (total 15 > 10).
#     Deterministic ascending-buyer-bus order: buyer 1 served first (gets 7, remaining=3),
#     buyer 2 gets min(8,3)=3 (unmet=5). Expected: credited=[7,3], unmet=[0,5], sum credited=10.
competing_requests = [
    BuyerRequest(buyer_bus=2, seller_bus=3, requested_kWh=8.0, snapshot_id="compete"),  # listed out of order on purpose
    BuyerRequest(buyer_bus=1, seller_bus=3, requested_kWh=7.0, snapshot_id="compete"),
]
competing_records = allocate_seller_capacity(3, offered_kWh=10.0, requests=competing_requests)
by_buyer = {r.buyer_bus: r for r in competing_records}
check("competing buyers: buyer 1 (lower bus index, served first) gets full 7 kWh",
      by_buyer[1].credited_kWh == 7.0 and by_buyer[1].unmet_kWh == 0.0, str(by_buyer[1]))
check("competing buyers: buyer 2 gets remaining 3 kWh, 5 kWh unmet",
      by_buyer[2].credited_kWh == 3.0 and by_buyer[2].unmet_kWh == 5.0, str(by_buyer[2]))
check("competing buyers: total credited == offered exactly (10.0), nothing over-allocated",
      sum(r.credited_kWh for r in competing_records) == 10.0)
check("competing buyers: processing order is deterministic regardless of input list order",
      allocate_seller_capacity(3, 10.0, competing_requests) == allocate_seller_capacity(3, 10.0, list(reversed(competing_requests))))

# 7d. Partial fulfillment: reuse the competing-buyer scenario directly
# (total requested 15, total credited 10, total unmet 5) and check
# fulfillment_rate against it -- previously this scenario existed but
# fulfillment_rate() was never actually called on it.
partial_rate = fulfillment_rate(competing_records)
check("partial fulfillment: total requested is 15.0 kWh (7+8)",
      sum(r.requested_kWh for r in competing_records) == 15.0,
      str(sum(r.requested_kWh for r in competing_records)))
check("partial fulfillment: total credited is 10.0 kWh (7+3)",
      sum(r.credited_kWh for r in competing_records) == 10.0,
      str(sum(r.credited_kWh for r in competing_records)))
check("partial fulfillment: total unmet is 5.0 kWh, and it is counted within the 15.0 kWh "
      "denominator (not subtracted out of it)",
      sum(r.unmet_kWh for r in competing_records) == 5.0
      and sum(r.requested_kWh for r in competing_records) == 15.0)
check("fulfillment_rate(competing_records) == 10/15 within FLOAT_TOLERANCE",
      partial_rate is not None and abs(partial_rate - (10.0 / 15.0)) <= FLOAT_TOLERANCE,
      f"got {partial_rate}, expected {10.0/15.0}")

# 7e. Seller attribution: a request whose seller_bus does not match the
# seller_bus argument must be rejected, not silently processed under the
# wrong seller's capacity.
try:
    allocate_seller_capacity(3, 10.0, [BuyerRequest(buyer_bus=1, seller_bus=8, requested_kWh=5.0, snapshot_id="mismatch")])
    check("mismatched seller_bus on a request is rejected", False, "did not raise")
except ValueError:
    check("mismatched seller_bus on a request is rejected", True)

# 7f. Duplicate-buyer tie-breaking: two requests sharing the same
# (buyer_bus, seller_bus, snapshot_id) key are rejected as invalid input,
# per the chosen deterministic policy (reject, don't silently pick one by
# input order).
duplicate_requests = [
    BuyerRequest(buyer_bus=1, seller_bus=3, requested_kWh=4.0, snapshot_id="dup-test"),
    BuyerRequest(buyer_bus=1, seller_bus=3, requested_kWh=6.0, snapshot_id="dup-test"),
]
try:
    allocate_seller_capacity(3, 10.0, duplicate_requests)
    check("duplicate (buyer_bus, seller_bus, snapshot_id) request keys are rejected", False, "did not raise")
except ValueError:
    check("duplicate (buyer_bus, seller_bus, snapshot_id) request keys are rejected", True)
# Confirm this holds regardless of input order (not a quirk of one ordering).
try:
    allocate_seller_capacity(3, 10.0, list(reversed(duplicate_requests)))
    check("duplicate-key rejection holds regardless of input order", False, "did not raise")
except ValueError:
    check("duplicate-key rejection holds regardless of input order", True)


# ---------------------------------------------------------------------------
# 8. Zero total requested energy -> fulfillment_rate behavior
# ---------------------------------------------------------------------------
print("\n=== 8. Zero total requested energy ===")
all_zero_records = no_gating_baseline_policy({3: 0.0, 8: 0.0}, snapshot_id="all-zero")
rate = fulfillment_rate(all_zero_records)
check("fulfillment_rate is None (undefined) when total requested is zero, not an exception or a silent 0/1",
      rate is None, f"got {rate}")
check("fulfillment_rate([]) is also None", fulfillment_rate([]) is None)
check("buyer_full_fulfillment_rate([]) is None", buyer_full_fulfillment_rate([]) is None)


# ---------------------------------------------------------------------------
# 9. Numeric validation: NaN, +-infinity, and negative values must be
#    rejected explicitly (via math.isfinite), not silently accepted because
#    a bare `< 0` comparison with NaN is always False.
# ---------------------------------------------------------------------------
print("\n=== 9. Numeric validation (NaN / infinity / negative) ===")

BAD_VALUES = [("NaN", float("nan")), ("+infinity", float("inf")), ("-infinity", float("-inf")),
              ("negative", -5.0)]

# 9a. SellerOffer
for label, bad in BAD_VALUES:
    expect_value_error(f"SellerOffer rejects offered_kWh={label}",
                        lambda bad=bad: SellerOffer(seller_bus=3, offered_kWh=bad, snapshot_id="bad-seller-offer"))

# 9b. BuyerRequest
for label, bad in BAD_VALUES:
    expect_value_error(f"BuyerRequest rejects requested_kWh={label}",
                        lambda bad=bad: BuyerRequest(buyer_bus=3, seller_bus=3, requested_kWh=bad, snapshot_id="bad-buyer-request"))

# 9c. SettlementRecord -- each of the three energy fields, with the OTHER
# two left at otherwise-consistent finite values (10.0 = 5.0 + 5.0), so a
# failure here is specifically about the one bad field, not a side effect
# of the other two already being inconsistent.
NONFINITE_VALUES = [("NaN", float("nan")), ("+infinity", float("inf")), ("-infinity", float("-inf"))]
for field in ("requested_kWh", "credited_kWh", "unmet_kWh"):
    for label, bad in NONFINITE_VALUES:
        base = dict(buyer_bus=3, seller_bus=3, requested_kWh=10.0, credited_kWh=5.0,
                    unmet_kWh=5.0, snapshot_id="bad-settlement")
        base[field] = bad
        expect_value_error(f"SettlementRecord rejects {field}={label} (other fields otherwise consistent)",
                            lambda base=dict(base): SettlementRecord(**base))

# 9c-bis. SettlementRecord -- ordinary (finite) negative values, as opposed
# to NaN/infinity above. Each case keeps the ledger identity itself
# consistent (requested == credited + unmet exactly), so the only reason
# construction should fail is the negativity check, not the identity check
# or the finiteness check -- isolating that specific guard.
expect_value_error(
    "SettlementRecord rejects requested_kWh=-5.0 with credited=-5.0, unmet=0.0 (identity holds: -5 = -5+0)",
    lambda: SettlementRecord(buyer_bus=3, seller_bus=3, requested_kWh=-5.0, credited_kWh=-5.0,
                              unmet_kWh=0.0, snapshot_id="neg-requested"))
expect_value_error(
    "SettlementRecord rejects credited_kWh=-3.0 with requested=7.0, unmet=10.0 (identity holds: 7 = -3+10)",
    lambda: SettlementRecord(buyer_bus=3, seller_bus=3, requested_kWh=7.0, credited_kWh=-3.0,
                              unmet_kWh=10.0, snapshot_id="neg-credited"))
expect_value_error(
    "SettlementRecord rejects unmet_kWh=-3.0 with requested=7.0, credited=10.0 (identity holds: 7 = 10-3)",
    lambda: SettlementRecord(buyer_bus=3, seller_bus=3, requested_kWh=7.0, credited_kWh=10.0,
                              unmet_kWh=-3.0, snapshot_id="neg-unmet"))

# 9d. allocate_seller_capacity -- direct, explicit validation of the offer
# and of a request's quantity, not merely relying on the dataclasses above
# (this function must defend itself regardless of caller trust).
expect_value_error("allocate_seller_capacity rejects non-finite offered_kWh directly",
                    lambda: allocate_seller_capacity(3, float("nan"),
                        [BuyerRequest(buyer_bus=3, seller_bus=3, requested_kWh=5.0, snapshot_id="x")]))
expect_value_error("allocate_seller_capacity rejects non-finite requested_kWh directly",
                    lambda: allocate_seller_capacity(3, 10.0,
                        [BuyerRequest(buyer_bus=3, seller_bus=3, requested_kWh=float("inf"), snapshot_id="x")]))

# 9e. kwh_to_mw -- duration and energy, each finite/positive requirement
expect_value_error("kwh_to_mw rejects hours=0", lambda: kwh_to_mw(100.0, hours=0.0))
expect_value_error("kwh_to_mw rejects hours=-1 (negative duration)", lambda: kwh_to_mw(100.0, hours=-1.0))
expect_value_error("kwh_to_mw rejects hours=NaN", lambda: kwh_to_mw(100.0, hours=float("nan")))
expect_value_error("kwh_to_mw rejects hours=+infinity", lambda: kwh_to_mw(100.0, hours=float("inf")))
expect_value_error("kwh_to_mw rejects hours=-infinity", lambda: kwh_to_mw(100.0, hours=float("-inf")))
expect_value_error("kwh_to_mw rejects energy_kWh=-1 (negative energy)", lambda: kwh_to_mw(-1.0, hours=1.0))
expect_value_error("kwh_to_mw rejects energy_kWh=NaN", lambda: kwh_to_mw(float("nan"), hours=1.0))
expect_value_error("kwh_to_mw rejects energy_kWh=+infinity", lambda: kwh_to_mw(float("inf"), hours=1.0))
expect_value_error("kwh_to_mw rejects energy_kWh=-infinity", lambda: kwh_to_mw(float("-inf"), hours=1.0))

# 9e-bis. Non-numeric inputs (str, None) to the public numeric APIs.
# Decided contract: TypeError for wrong TYPE (str/None), ValueError for a
# correctly-typed number that's out of range (NaN/inf/negative, tested
# above) -- the standard Python convention, and already what happens
# naturally here: math.isfinite() itself raises TypeError for a non-real
# argument before any of this module's own ValueError checks run. Checked
# directly (not assumed) across every public entry point below; no
# implementation change was needed because behavior was already consistent.
for bad_label, bad_value in (("a string", "5.0"), ("None", None)):
    expect_type_error(f"SellerOffer rejects offered_kWh={bad_label} with TypeError",
                       lambda bad_value=bad_value: SellerOffer(seller_bus=3, offered_kWh=bad_value, snapshot_id="x"))
    expect_type_error(f"BuyerRequest rejects requested_kWh={bad_label} with TypeError",
                       lambda bad_value=bad_value: BuyerRequest(buyer_bus=3, seller_bus=3, requested_kWh=bad_value, snapshot_id="x"))
    expect_type_error(f"SettlementRecord rejects requested_kWh={bad_label} with TypeError",
                       lambda bad_value=bad_value: SettlementRecord(buyer_bus=3, seller_bus=3, requested_kWh=bad_value,
                                                                     credited_kWh=5.0, unmet_kWh=5.0, snapshot_id="x"))
    expect_type_error(f"allocate_seller_capacity rejects offered_kWh={bad_label} with TypeError",
                       lambda bad_value=bad_value: allocate_seller_capacity(3, bad_value,
                           [BuyerRequest(buyer_bus=3, seller_bus=3, requested_kWh=5.0, snapshot_id="x")]))
    expect_type_error(f"kwh_to_mw rejects energy_kWh={bad_label} with TypeError",
                       lambda bad_value=bad_value: kwh_to_mw(bad_value, hours=1.0))
    expect_type_error(f"kwh_to_mw rejects hours={bad_label} with TypeError",
                       lambda bad_value=bad_value: kwh_to_mw(100.0, hours=bad_value))

# 9f. Existing valid conversions/allocations still work unchanged (regression
# guard specifically for this fix -- the main worked example below exercises
# this too, but these pin the exact previously-reported numbers).
check("kwh_to_mw(1000, hours=1.0) still == 1.0 after adding validation",
      abs(kwh_to_mw(1000.0, hours=1.0) - 1.0) < 1e-12)
_valid_rerun = no_gating_baseline_policy({3: 12.5, 8: 0.0, 11: 7.3}, snapshot_id="post-fix-regression")
check("no_gating_baseline_policy with valid inputs still produces the same ledger after adding validation",
      [(r.seller_bus, r.credited_kWh, r.unmet_kWh) for r in _valid_rerun] == [(3, 12.5, 0.0), (8, 0.0, 0.0), (11, 7.3, 0.0)],
      str(_valid_rerun))


# ---------------------------------------------------------------------------
# Evidence: one worked scenario using real archetype-driven data
# ---------------------------------------------------------------------------
print("\n=== Worked scenario: real archetype-driven data, one illustrative snapshot ===")
print("(day=0, hour=6 -- the first daylight hour. This is NOT the eventual max/min")
print(" snapshot-selection procedure from spec Sec. 6, which is a later stage's job;")
print(" this is a single fixed point used only to demonstrate the ledger with real data.)")

seller_offers = {}
for bus, archetype_name in BUS_ARCHETYPE_ASSIGNMENT.items():
    events = archetype_trades(ARCHETYPES[archetype_name], n_days=1, seed=bus_seed(bus))
    first_event = events[0]  # day=0, hour=DAYLIGHT_HOURS[0]=6
    seller_offers[bus] = first_event.delivered_kWh

worked_records = no_gating_baseline_policy(seller_offers, snapshot_id="day0-hour6")

print(f"\n{'bus':>4} {'archetype':>20} {'requested_kWh':>14} {'credited_kWh':>13} {'unmet_kWh':>10}")
for r in sorted(worked_records, key=lambda r: r.seller_bus):
    archetype_name = BUS_ARCHETYPE_ASSIGNMENT[r.seller_bus]
    print(f"{r.seller_bus:>4} {archetype_name:>20} {r.requested_kWh:>14.4f} {r.credited_kWh:>13.4f} {r.unmet_kWh:>10.4f}")

total_requested = sum(r.requested_kWh for r in worked_records)
total_credited = sum(r.credited_kWh for r in worked_records)
total_unmet = sum(r.unmet_kWh for r in worked_records)
rate = fulfillment_rate(worked_records)
buyer_rate = buyer_full_fulfillment_rate(worked_records)
print(f"\nTotals: requested={total_requested:.4f} kWh, credited={total_credited:.4f} kWh, "
      f"unmet={total_unmet:.4f} kWh")
print(f"FulfillmentRate (ratio of sums) = {rate}")
print(f"Buyer full-fulfillment rate (supplementary) = {buyer_rate}")
print(f"Equivalent sgen substitution in MW (spec Sec. 1.1 conversion): "
      f"{ {b: round(kwh_to_mw(v), 6) for b, v in seller_offers.items()} }")

check("worked scenario: no-gating policy credits 100% of every request",
      rate == 1.0, f"expected 1.0, got {rate}")
check("worked scenario: unmet is exactly 0 everywhere (no gating applied)", total_unmet == 0.0)
check("worked scenario total differs from BVB's published sgen total (expected -- never asserted equal)",
      abs(sum(seller_offers.values()) / 1000.0 - bvb_total_sgen_mw) > FLOAT_TOLERANCE,
      "unexpectedly matched BVB exactly -- re-examine whether this is coincidence")

print(f"\n{_checks_run} checks run, all passed.")
