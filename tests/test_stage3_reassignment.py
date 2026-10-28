"""
Stage 3 acceptance tests: reassignment (Policy 3), src/p2p_allocation.py's
policy_3_reassignment and policy_3_fulfillment_rate. Plain assertion-based
script, matching the existing Stage 1/2 convention.

Run from the project root: python -I tests/test_stage3_reassignment.py

Covers P2P_ALLOCATION_MODEL_SPEC.md (Revision 4) acceptance tests 12 and 13:
  12. 100%-subscription ledger equivalence: Policy 3's full ledger (not
      just dispatch) is IDENTICAL to Policy 2's -- the primary scenario's
      proven no-op.
  13. 50%-subscription: capacity constraints, determinism, and a MEASURED
      (not assumed) fulfillment-rate comparison against Policy 2 at the
      same subscription level.

Does not modify, re-test, or duplicate Stage 1's or Stage 2's own test
suites -- run those separately to confirm they remain unaffected by the
backward-compatible subscription_fraction parameter added to Stage 2's
policy functions in this stage.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.p2p_allocation import (
    ELIGIBLE_SELLER_BUSES, FLOAT_TOLERANCE,
    policy_0_no_curtailment_control, policy_2_reliability_gated,
    policy_3_reassignment, policy_3_fulfillment_rate,
    fulfillment_rate, reliability_gated_policy,
)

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


def expect_type_error(name: str, fn):
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except TypeError:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of TypeError: {e}")


def expect_error_mentioning_subscription_fraction(name: str, fn, expected_type):
    """Confirms both the exception type AND that the message identifies
    subscription_fraction explicitly -- not just any error of the right type."""
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except expected_type as e:
        check(name, "subscription_fraction" in str(e), f"raised {type(e).__name__} but message doesn't mention "
              f"subscription_fraction: {e}")
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of {expected_type.__name__}: {e}")


def _sorted_records(records):
    return sorted(records, key=lambda r: (r.seller_bus, r.buyer_bus))


# ---------------------------------------------------------------------------
# 0. subscription_fraction validation -- all five public entry points.
# ---------------------------------------------------------------------------
print("=== 0. subscription_fraction validation (all five entry points) ===")

ENTRY_POINTS = {
    "reliability_gated_policy": lambda sub: reliability_gated_policy(
        {3: 10.0}, {3: 0.9}, 0.5, "x", apply_curtailment=True, subscription_fraction=sub),
    "policy_0_no_curtailment_control": lambda sub: policy_0_no_curtailment_control(
        {3: 10.0}, {3: 0.9}, 0.5, "x", subscription_fraction=sub),
    "policy_2_reliability_gated": lambda sub: policy_2_reliability_gated(
        {3: 10.0}, {3: 0.9}, 0.5, "x", subscription_fraction=sub),
    "policy_3_reassignment": lambda sub: policy_3_reassignment(
        {3: 10.0}, {3: 0.9}, 0.5, "x", subscription_fraction=sub),
    "policy_3_fulfillment_rate": lambda sub: policy_3_fulfillment_rate({3: 10.0}, sub, []),
}

INVALID_SUBSCRIPTION_VALUES = [
    ("-0.1", -0.1, ValueError),
    ("1.1", 1.1, ValueError),
    ("NaN", float("nan"), ValueError),
    ("+infinity", float("inf"), ValueError),
    ("-infinity", float("-inf"), ValueError),
    ('"0.5" (numeric string)', "0.5", TypeError),
    ("None", None, TypeError),
    ("True (bool)", True, TypeError),
]

for entry_name, call in ENTRY_POINTS.items():
    for label, bad_value, expected_exc in INVALID_SUBSCRIPTION_VALUES:
        expect_error_mentioning_subscription_fraction(
            f"{entry_name} rejects subscription_fraction={label}, error names subscription_fraction",
            lambda call=call, bad_value=bad_value: call(bad_value),
            expected_exc)

# Invalid values must be rejected even with empty seller_offers/scores --
# validation must not be skipped just because there's nothing else to do.
expect_error_mentioning_subscription_fraction(
    "policy_2_reliability_gated rejects subscription_fraction=1.5 even with empty seller_offers",
    lambda: policy_2_reliability_gated({}, {}, 0.5, "x", subscription_fraction=1.5), ValueError)
expect_error_mentioning_subscription_fraction(
    "policy_3_reassignment rejects subscription_fraction=NaN even with empty seller_offers",
    lambda: policy_3_reassignment({}, {}, 0.5, "x", subscription_fraction=float("nan")), ValueError)
expect_error_mentioning_subscription_fraction(
    "policy_3_fulfillment_rate rejects subscription_fraction=None even with empty seller_offers",
    lambda: policy_3_fulfillment_rate({}, None, []), TypeError)

# Negative subscription_fraction combined with a zero offer previously
# silently "succeeded" with a degenerate requested_kWh=-0.0 (since
# -0.0 >= 0 is True in Python) -- must now be rejected outright.
expect_error_mentioning_subscription_fraction(
    "policy_2_reliability_gated rejects negative subscription_fraction even when offered_kWh=0.0 "
    "(previously silently 'succeeded' with requested_kWh=-0.0)",
    lambda: policy_2_reliability_gated({3: 0.0}, {3: 0.9}, 0.5, "x", subscription_fraction=-0.5), ValueError)
expect_error_mentioning_subscription_fraction(
    "policy_3_fulfillment_rate rejects negative subscription_fraction with a zero offer",
    lambda: policy_3_fulfillment_rate({3: 0.0}, -0.1, []), ValueError)

# Valid boundary values 0.0 and 1.0, and the omitted-default case, must
# still work exactly as before.
for sub in (0.0, 1.0):
    r_boundary, _ = policy_2_reliability_gated({3: 10.0}, {3: 0.9}, 0.5, "x", subscription_fraction=sub)
    check(f"policy_2_reliability_gated accepts valid boundary subscription_fraction={sub}",
          r_boundary[0].requested_kWh == 10.0 * sub, str(r_boundary))
    r3_boundary, _ = policy_3_reassignment({3: 10.0}, {3: 0.9}, 0.5, "x", subscription_fraction=sub)
    check(f"policy_3_reassignment accepts valid boundary subscription_fraction={sub}",
          r3_boundary[0].requested_kWh == 10.0 * sub, str(r3_boundary))
# total_requested = 10.0*1.0 = 10.0 (nonzero) and total_credited = 0 (no
# records passed in), so the correct result is 0.0, not None -- None is
# reserved for a zero-DEMAND (total_requested==0) scenario, tested below.
check("policy_3_fulfillment_rate accepts valid boundary subscription_fraction=1.0 (no raise) and "
      "computes 0.0/10.0 == 0.0 correctly for an empty records list",
      policy_3_fulfillment_rate({3: 10.0}, 1.0, []) == 0.0)

# Genuine zero-TOTAL-DEMAND case (distinct from the 0.0/10.0==0.0 case
# above): offered_kWh=0.0 with a VALID subscription_fraction, so
# total_requested is actually 0 -- this is the only scenario where None
# (undefined) is the correct result, matching Stage 1's fulfillment_rate()
# convention for the same situation.
check("policy_3_fulfillment_rate returns None for genuine zero total demand (offered_kWh=0.0, valid subscription_fraction=1.0)",
      policy_3_fulfillment_rate({3: 0.0}, 1.0, []) is None)
check("policy_3_fulfillment_rate returns None for genuine zero total demand with empty seller_offers too",
      policy_3_fulfillment_rate({}, 1.0, []) is None)

r_default, _ = policy_2_reliability_gated({3: 10.0}, {3: 0.9}, 0.5, "x")
check("default subscription_fraction (omitted) still behaves as 1.0, preserving prior behavior",
      r_default[0].requested_kWh == 10.0)


# ---------------------------------------------------------------------------
# 1. Acceptance test 12: 100%-subscription ledger equivalence, Policy 2 == Policy 3
#    -- the FULL ledger (records AND decisions), not just dispatch.
# ---------------------------------------------------------------------------
print("=== 1. Acceptance test 12: Policy 2 == Policy 3 at 100% subscription ===")

SCENARIOS_100PCT = [
    ({3: 10.0, 8: 5.0, 11: 20.0}, {3: 0.8, 8: 0.3, 11: 0.6}, 0.5),   # one rejected, two accepted
    ({3: 10.0, 4: 5.0, 5: 3.0}, {3: 0.9, 4: 0.9, 5: 0.9}, 0.5),      # all accepted (never exercises reassignment anyway)
    ({3: 10.0, 4: 5.0, 5: 3.0}, {3: 0.1, 4: 0.2, 5: 0.3}, 0.5),      # all rejected (nowhere to reassign to)
    ({3: 0.0, 8: 0.0}, {3: 0.3, 8: 0.9}, 0.5),                       # zero offers mixed with rejection
]

for seller_offers, scores, threshold in SCENARIOS_100PCT:
    p2_records, p2_decisions = policy_2_reliability_gated(seller_offers, scores, threshold, "test-100pct")
    p3_records, p3_decisions = policy_3_reassignment(seller_offers, scores, threshold, "test-100pct")
    check(f"100% subscription, {seller_offers}: Policy 3 ledger == Policy 2 ledger exactly",
          _sorted_records(p2_records) == _sorted_records(p3_records),
          f"p2={p2_records} p3={p3_records}")
    check(f"100% subscription, {seller_offers}: Policy 3 decisions == Policy 2 decisions exactly",
          p2_decisions == p3_decisions)
    check(f"100% subscription, {seller_offers}: Policy 3 never produces more records than Policy 2 "
          f"(reassignment is a structural no-op, not just a numeric coincidence)",
          len(p3_records) == len(p2_records))


# ---------------------------------------------------------------------------
# 2. Acceptance test 13a: 50%-subscription capacity constraints
# ---------------------------------------------------------------------------
print("\n=== 2. Acceptance test 13a: 50%-subscription capacity constraints ===")

seller_offers = {3: 10.0, 8: 5.0, 11: 20.0}
scores = {3: 0.8, 8: 0.3, 11: 0.6}  # bus 8 rejected
threshold = 0.5

p3_records_50, p3_decisions_50 = policy_3_reassignment(seller_offers, scores, threshold, "test-50pct",
                                                         subscription_fraction=0.5)
print(f"  Policy 3 (50% subscription) records: {p3_records_50}")

for seller_bus, offered_kWh in seller_offers.items():
    total_credited_from_this_seller = sum(r.credited_kWh for r in p3_records_50 if r.seller_bus == seller_bus)
    check(f"bus {seller_bus}: total credited from this seller ({total_credited_from_this_seller}) "
          f"never exceeds its offered capacity ({offered_kWh})",
          total_credited_from_this_seller <= offered_kWh + FLOAT_TOLERANCE)

for r in p3_records_50:
    check(f"ledger identity holds for every Policy 3 record (seller {r.seller_bus} -> buyer {r.buyer_bus})",
          abs(r.requested_kWh - (r.credited_kWh + r.unmet_kWh)) <= FLOAT_TOLERANCE, str(r))

# Hand-verified expected outcome for this exact scenario (traced manually
# before writing this test): bus 8's 50%-subscription request (2.5 kWh)
# gets fully reassigned to bus 3 (first accepted candidate in ascending
# order), which has 10 - 5 = 5.0 kWh of spare capacity.
by_pair = {(r.seller_bus, r.buyer_bus): r for r in p3_records_50}
check("bus 8's unmet demand (2.5 kWh) is fully reassigned to bus 3 (hand-verified expected outcome)",
      by_pair[(3, 8)].credited_kWh == 2.5 and by_pair[(3, 8)].unmet_kWh == 0.0,
      str(by_pair.get((3, 8))))
check("bus 8's own (curtailed) seller relationship still shows credited=0, unmet=2.5",
      by_pair[(8, 8)].credited_kWh == 0.0 and by_pair[(8, 8)].unmet_kWh == 2.5,
      str(by_pair[(8, 8)]))


# ---------------------------------------------------------------------------
# 3. Acceptance test 13b: determinism at 50% subscription
# ---------------------------------------------------------------------------
print("\n=== 3. Acceptance test 13b: determinism ===")
p3_records_50_again, p3_decisions_50_again = policy_3_reassignment(
    seller_offers, scores, threshold, "test-50pct", subscription_fraction=0.5)
check("policy_3_reassignment is deterministic across repeated calls (50% subscription)",
      p3_records_50 == p3_records_50_again and p3_decisions_50 == p3_decisions_50_again)

# Reassignment candidate order must not depend on dict insertion order.
reordered_offers = {11: 20.0, 8: 5.0, 3: 10.0}  # same content, different insertion order
reordered_scores = {11: 0.6, 8: 0.3, 3: 0.8}
p3_reordered, _ = policy_3_reassignment(reordered_offers, reordered_scores, threshold, "test-50pct",
                                         subscription_fraction=0.5)
check("policy_3_reassignment result is independent of input dict insertion order",
      _sorted_records(p3_reordered) == _sorted_records(p3_records_50),
      f"{p3_reordered} != {p3_records_50}")


# ---------------------------------------------------------------------------
# 4. Acceptance test 13c: MEASURED (not assumed) fulfillment-rate comparison
#    against Policy 2 at the SAME 50% subscription level.
# ---------------------------------------------------------------------------
print("\n=== 4. Acceptance test 13c: measured fulfillment-rate comparison ===")
p2_records_50, _ = policy_2_reliability_gated(seller_offers, scores, threshold, "test-50pct",
                                               subscription_fraction=0.5)

# Policy 2 has exactly one record per buyer, so the generic Stage 1
# fulfillment_rate() is safe to use directly on it.
rate_p2 = fulfillment_rate(p2_records_50)
# Policy 3 can have multiple records per reassigned buyer -- using the
# generic fulfillment_rate() here would double-count the denominator
# (see policy_3_reassignment's docstring). Demonstrate that concretely:
naive_rate_p3 = fulfillment_rate(p3_records_50)
rate_p3 = policy_3_fulfillment_rate(seller_offers, 0.5, p3_records_50)

print(f"  Policy 2 (50% subscription) fulfillment rate: {rate_p2}")
print(f"  Policy 3 (50% subscription) fulfillment rate, correct denominator: {rate_p3}")
print(f"  Policy 3 fulfillment rate via the NAIVE generic helper (for comparison, shown as a cautionary "
      f"example, not used as a result): {naive_rate_p3}")

check("Policy 2 and Policy 3's correct fulfillment-rate denominators match (same shared denominator)",
      abs(sum(r.requested_kWh for r in p2_records_50) -
          sum(offered * 0.5 for offered in seller_offers.values())) <= FLOAT_TOLERANCE)
check("the naive generic fulfillment_rate() on Policy 3's raw output differs from the correct one "
      "(demonstrating why it must not be used once reassignment has fired)",
      naive_rate_p3 != rate_p3, f"naive={naive_rate_p3} correct={rate_p3}")
check("Policy 3's fulfillment rate is measured, not assumed, and is reported with its actual sign here: "
      f"Policy3({rate_p3}) vs Policy2({rate_p2})",
      rate_p3 is not None and rate_p2 is not None)
check("in this constructed scenario, reassignment measurably IMPROVES fulfillment at 50% subscription "
      "(reported as a measured fact about this scenario, not a general claim)",
      rate_p3 > rate_p2, f"p3={rate_p3}, p2={rate_p2}")


# ---------------------------------------------------------------------------
# 5. Edge cases: empty input, all-rejected, no eligible candidates with spare
# ---------------------------------------------------------------------------
print("\n=== 5. Edge cases ===")
p3_empty, d_empty = policy_3_reassignment({}, {}, 0.5, "empty")
check("policy_3_reassignment handles empty input gracefully", p3_empty == [] and d_empty == [])

all_rejected_offers = {3: 10.0, 4: 5.0}
all_rejected_scores = {3: 0.1, 4: 0.1}
p3_all_rejected, _ = policy_3_reassignment(all_rejected_offers, all_rejected_scores, 0.5, "all-rejected",
                                            subscription_fraction=0.5)
check("when every seller is rejected, no reassignment record is created (no accepted candidates exist)",
      len(p3_all_rejected) == len(all_rejected_offers),
      str(p3_all_rejected))
for r in p3_all_rejected:
    check(f"all-rejected scenario: bus {r.seller_bus}'s own buyer is fully unmet",
          r.credited_kWh == 0.0 and r.unmet_kWh == r.requested_kWh, str(r))

# WKA7 still rejected through the Stage 3 policy path
expect_value_error("policy_3_reassignment still rejects WKA7 (bus 7)",
                    lambda: policy_3_reassignment({7: 1.5}, {7: 0.9}, 0.5, "x"))
check("7 is still outside ELIGIBLE_SELLER_BUSES (Stage 1 unchanged)", 7 not in ELIGIBLE_SELLER_BUSES)

# Missing score
expect_value_error("policy_3_reassignment rejects a seller_offers key missing from scores",
                    lambda: policy_3_reassignment({3: 10.0, 8: 5.0}, {3: 0.8}, 0.5, "x"))


# ---------------------------------------------------------------------------
# 6. Multiple rejected buyers competing for limited spare capacity across
#    multiple accepted sellers (found correct by direct probe in the prior
#    audit, but not covered by this suite until now).
# ---------------------------------------------------------------------------
print("\n=== 6. Multiple rejected buyers competing for limited spare, multiple accepted candidates ===")

multi_offers = {3: 10.0, 4: 6.0, 8: 20.0, 9: 20.0}  # 3,4 accepted; 8,9 rejected
multi_scores = {3: 0.9, 4: 0.9, 8: 0.1, 9: 0.1}
multi_records, multi_decisions = policy_3_reassignment(multi_offers, multi_scores, 0.5, "multi-reject",
                                                         subscription_fraction=0.5)
print(f"  records: {_sorted_records(multi_records)}")

for seller_bus, offered in multi_offers.items():
    total_credited = sum(r.credited_kWh for r in multi_records if r.seller_bus == seller_bus)
    check(f"bus {seller_bus}: aggregate credited across ALL records ({total_credited}) <= offered ({offered})",
          total_credited <= offered + FLOAT_TOLERANCE)

for rejected_bus in (8, 9):
    credited_as_seller = sum(r.credited_kWh for r in multi_records if r.seller_bus == rejected_bus)
    check(f"rejected bus {rejected_bus} is never credited as a seller", credited_as_seller == 0.0)

bus8_total = sum(r.credited_kWh for r in multi_records if r.buyer_bus == 8)
bus9_total = sum(r.credited_kWh for r in multi_records if r.buyer_bus == 9)
check("earlier-processed rejected buyer (bus 8, lower index) claims spare before the later one (bus 9)",
      bus8_total == 8.0 and bus9_total == 0.0, f"bus8={bus8_total}, bus9={bus9_total}")
check("bus 9 (no spare left) is fully unmet",
      sum(r.unmet_kWh for r in multi_records if r.buyer_bus == 9) == 10.0)

print(f"\n{_checks_run} checks run, all passed.")
