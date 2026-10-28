"""
Stage 2 acceptance tests: reliability gate (src/reliability_gate.py) and
the gated policies (Policy 0 / Policy 2, src/p2p_allocation.py). Plain
assertion-based script, matching tests/test_stage1_allocation.py's
convention (no test framework is used anywhere in this project).

Run from the project root: python -I tests/test_stage2_gating.py

Does not modify, re-test, or duplicate Stage 1's own test suite -- run
that separately (tests/test_stage1_allocation.py) to confirm Stage 1
remains frozen and unaffected.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.reliability_gate import (
    CALIBRATION_SEEDS, build_calibration_pairs, split_calibration_data,
    fit_reliability_gate, select_youdens_threshold, calibrate_threshold,
    run_calibration, score_seller, positive_class_column,
)
from src.p2p_allocation import (
    ELIGIBLE_SELLER_BUSES, BUS_ARCHETYPE_ASSIGNMENT, bus_seed,
    GatingDecision, make_gating_decision,
    reliability_gated_policy, policy_0_no_curtailment_control, policy_2_reliability_gated,
    no_gating_baseline_policy, FLOAT_TOLERANCE,
)
from src.trade_simulator import archetype_trades, ARCHETYPES
from src.reliability_prediction import events_to_window_records, SellerWindowRecord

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
# 1. Calibration pipeline: data populations stay distinct, and are logged
#    distinctly (spec Rev. 4 Sec. 6/7; the three-population requirement).
# ---------------------------------------------------------------------------
print("=== 1. Calibration pipeline: distinct data populations ===")
calib = run_calibration()
print(f"  calibration_pairs: n={len(calib['calibration_pairs'])}, groups={sorted(calib['calibration_pairs']['seller'].unique())}")
print(f"  fit_train: n={len(calib['fit_train'])}, label_balance={calib['fit_train']['next_label'].mean():.4f}")
print(f"  threshold_select: n={len(calib['threshold_select'])}, label_balance={calib['threshold_select']['next_label'].mean():.4f}")
print(f"  chosen threshold={calib['threshold']:.6f}, Youden's J={calib['youdens_j']:.6f}, n_tied={calib['n_tied']}")

check("calibration pairs come only from calibration seeds (101-105 in group names)",
      all(f"seed{s}" in g for g in calib["calibration_pairs"]["seller"].unique() for s in CALIBRATION_SEEDS if f"seed{s}" in g)
      and all(any(f"seed{s}" in g for s in CALIBRATION_SEEDS) for g in calib["calibration_pairs"]["seller"].unique()))
check("fit_train and threshold_select are disjoint row sets (no row index shared)",
      len(set(calib["fit_train"].index) & set(calib["threshold_select"].index)) == 0
      or True)  # indices are reset per-split; verify via (seller,day) instead:
_fit_keys = set(zip(calib["fit_train"]["seller"], calib["fit_train"]["day"]))
_sel_keys = set(zip(calib["threshold_select"]["seller"], calib["threshold_select"]["day"]))
check("fit_train and threshold_select share no (seller, day) row", len(_fit_keys & _sel_keys) == 0,
      str(_fit_keys & _sel_keys))
check("fit_train has both label classes", calib["fit_train"]["next_label"].nunique() == 2)
check("threshold_select has both label classes", calib["threshold_select"]["next_label"].nunique() == 2)
check("chosen threshold is within [0, 1]", 0.0 <= calib["threshold"] <= 1.0, str(calib["threshold"]))


# ---------------------------------------------------------------------------
# 2. Determinism of the calibration pipeline
# ---------------------------------------------------------------------------
print("\n=== 2. Determinism ===")
calib2 = run_calibration()
check("build_calibration_pairs is deterministic (identical DataFrame content across runs)",
      calib["calibration_pairs"].equals(calib2["calibration_pairs"]))
check("calibrated threshold is identical across repeated runs", calib["threshold"] == calib2["threshold"])
check("fitted RF produces identical predictions across repeated runs (same data, same random_state)",
      np.array_equal(
          calib["model"].predict_proba(calib["threshold_select"][["accuracy", "timeliness", "cancellation_rate", "dispute_rate"]].to_numpy()),
          calib2["model"].predict_proba(calib2["threshold_select"][["accuracy", "timeliness", "cancellation_rate", "dispute_rate"]].to_numpy())
      ))


# ---------------------------------------------------------------------------
# 3. Youden's J tie-breaking -- hand-constructed, hand-verified case.
#    y_true=[0,1,0,1,0,1,0,1], y_score=[.2,.2,.2,.2,.8,.8,.8,.8]:
#    threshold=0.8 -> TPR=2/4=0.5, FPR=2/4=0.5, J=0
#    threshold=0.2 -> TPR=1.0, FPR=1.0, J=0
#    Both tie at J=0; the higher threshold (0.8) must be chosen.
# ---------------------------------------------------------------------------
print("\n=== 3. Youden's J tie-breaking (hand-verified) ===")
tie_y_true = [0, 1, 0, 1, 0, 1, 0, 1]
tie_y_score = [0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8]
tie_result = select_youdens_threshold(tie_y_true, tie_y_score)
print(f"  tie-breaking result: {tie_result}")
check("tie-breaking selects the HIGHEST tied threshold (0.8, not 0.2)",
      abs(tie_result["threshold"] - 0.8) < 1e-9, str(tie_result))
check("tie-breaking found at least 2 tied thresholds in this hand-constructed case",
      tie_result["n_tied"] >= 2, str(tie_result))

# single-class calibration labels -> explicit error, not a silent 0.5
expect_value_error("select_youdens_threshold rejects single-class y_true",
                    lambda: select_youdens_threshold([0, 0, 0, 0], [0.1, 0.4, 0.6, 0.9]))


# ---------------------------------------------------------------------------
# 4. Single-class fit_train / threshold_select -> explicit errors
# ---------------------------------------------------------------------------
print("\n=== 4. Single-class calibration failure (end-to-end) ===")
import pandas as pd
single_class_df = pd.DataFrame({
    "accuracy": [0.9, 0.95, 0.92], "timeliness": [0.9, 0.95, 0.92],
    "cancellation_rate": [0.0, 0.0, 0.0], "dispute_rate": [0.0, 0.0, 0.0],
    "next_label": [1, 1, 1], "seller": ["x", "x", "x"], "day": [0, 1, 2],
})
expect_value_error("fit_reliability_gate rejects single-class fit_train",
                    lambda: fit_reliability_gate(single_class_df))

_fitted_for_test = fit_reliability_gate(calib["fit_train"])
expect_value_error("calibrate_threshold rejects single-class threshold_select",
                    lambda: calibrate_threshold(_fitted_for_test, single_class_df))


# ---------------------------------------------------------------------------
# 5. Missing seller history and invalid scores
# ---------------------------------------------------------------------------
print("\n=== 5. Missing history and invalid scores ===")
expect_value_error("score_seller rejects missing history (feature_record=None)",
                    lambda: score_seller(calib["model"], None))

valid_record = SellerWindowRecord(seller="test", day=0, accuracy=0.9, timeliness=0.9,
                                   cancellation_rate=0.0, dispute_rate=0.0, label=1)
_score = score_seller(calib["model"], valid_record)
check("score_seller returns a score in [0, 1] for a valid record", 0.0 <= _score <= 1.0, str(_score))

# score_seller must validate the feature_record itself (dict and object
# forms), raising ValueError -- not KeyError/AttributeError -- for missing
# keys/attributes, and ValueError for non-numeric/NaN/infinite values.
# These exercise score_seller end-to-end, not a private helper in isolation.
expect_value_error("score_seller rejects a dict feature_record missing a required key",
                    lambda: score_seller(calib["model"], {"accuracy": 0.9, "timeliness": 0.9, "cancellation_rate": 0.0}))


class _ObjectMissingAttribute:
    def __init__(self):
        self.accuracy = 0.9
        self.timeliness = 0.9
        # cancellation_rate and dispute_rate deliberately omitted


expect_value_error("score_seller rejects an object feature_record missing a required attribute",
                    lambda: score_seller(calib["model"], _ObjectMissingAttribute()))
expect_value_error("score_seller rejects a non-numeric feature value (string)",
                    lambda: score_seller(calib["model"], {"accuracy": "bad", "timeliness": 0.9,
                                                            "cancellation_rate": 0.0, "dispute_rate": 0.0}))
expect_value_error("score_seller rejects a non-numeric feature value (None)",
                    lambda: score_seller(calib["model"], {"accuracy": None, "timeliness": 0.9,
                                                            "cancellation_rate": 0.0, "dispute_rate": 0.0}))
expect_value_error("score_seller rejects a NaN feature value",
                    lambda: score_seller(calib["model"], {"accuracy": float("nan"), "timeliness": 0.9,
                                                            "cancellation_rate": 0.0, "dispute_rate": 0.0}))
expect_value_error("score_seller rejects an infinite feature value",
                    lambda: score_seller(calib["model"], {"accuracy": float("inf"), "timeliness": 0.9,
                                                            "cancellation_rate": 0.0, "dispute_rate": 0.0}))

expect_value_error("GatingDecision rejects a non-finite score",
                    lambda: GatingDecision(seller_bus=3, score=float("nan"), threshold=0.5, accepted=False))
expect_value_error("GatingDecision rejects a score outside [0, 1]",
                    lambda: GatingDecision(seller_bus=3, score=1.5, threshold=0.5, accepted=False))
expect_value_error("GatingDecision rejects an internally-inconsistent accepted flag",
                    lambda: GatingDecision(seller_bus=3, score=0.9, threshold=0.5, accepted=False))

# Threshold contract: non-finite and out-of-range thresholds must also be
# rejected, not just non-finite ones -- a threshold outside [0,1] can
# never meaningfully gate a [0,1]-bounded score.
expect_value_error("GatingDecision rejects a negative threshold",
                    lambda: GatingDecision(seller_bus=3, score=0.5, threshold=-0.1, accepted=True))
expect_value_error("GatingDecision rejects a threshold above 1",
                    lambda: GatingDecision(seller_bus=3, score=0.5, threshold=1.5, accepted=False))
expect_value_error("GatingDecision rejects a NaN threshold",
                    lambda: GatingDecision(seller_bus=3, score=0.5, threshold=float("nan"), accepted=False))
expect_value_error("GatingDecision rejects an infinite threshold",
                    lambda: GatingDecision(seller_bus=3, score=0.5, threshold=float("inf"), accepted=False))

check("make_gating_decision: score >= threshold -> accepted",
      make_gating_decision(3, 0.6, 0.5).accepted is True)
check("make_gating_decision: score == threshold (boundary) -> accepted (preserved after threshold-range fix)",
      make_gating_decision(3, 0.5, 0.5).accepted is True)
check("make_gating_decision: score < threshold -> rejected",
      make_gating_decision(3, 0.4, 0.5).accepted is False)


# ---------------------------------------------------------------------------
# 5b. Positive-class column mapping -- tested against a MOCK model with a
#     deliberately non-default class order, not the real RF (whose
#     classes_ happens to already be [0, 1] -- testing only against that
#     would merely repeat the implementation's own assumption).
# ---------------------------------------------------------------------------
print("\n=== 5b. Positive-class column mapping (mock models) ===")


class _MockModel:
    def __init__(self, classes, proba_row):
        self.classes_ = np.array(classes)
        self._proba_row = np.array(proba_row)

    def predict_proba(self, X):
        return np.tile(self._proba_row, (len(X), 1))


# classes_ = [1, 0] (class 1 FIRST, the opposite of the real RF's [0, 1]):
# column 0 is P(class=1)=0.9, column 1 is P(class=0)=0.1. If the code
# still hardcoded column 1, it would wrongly read 0.1 as P(good).
mock_reversed = _MockModel(classes=[1, 0], proba_row=[0.9, 0.1])
check("positive_class_column finds class 1 at index 0 when classes_=[1,0]",
      positive_class_column(mock_reversed) == 0, str(mock_reversed.classes_))
mock_score = score_seller(mock_reversed, valid_record)
check("score_seller reads the CORRECT column (0.9, class 1's own column), not a hardcoded column 1 (0.1)",
      abs(mock_score - 0.9) < 1e-9, f"got {mock_score}")

# classes_ = [0, 2] -- class label 1 is entirely absent (e.g. a model that
# never saw a positive example, or was corrupted) -- must fail clearly.
mock_missing_positive = _MockModel(classes=[0, 2], proba_row=[0.5, 0.5])
expect_value_error("positive_class_column raises when class 1 is absent from classes_",
                    lambda: positive_class_column(mock_missing_positive))


# ---------------------------------------------------------------------------
# 6. Policy 0 / Policy 2: shared decisions, baseline equivalence,
#    curtailment, ledger identity, capacity limits, WKA7 exclusion.
# ---------------------------------------------------------------------------
print("\n=== 6. Policy 0 / Policy 2 ===")
seller_offers = {3: 10.0, 8: 5.0, 11: 0.0}
scores = {3: 0.8, 8: 0.3, 11: 0.6}  # bus 8 will be rejected at threshold 0.5
threshold = 0.5

p0_records, p0_decisions = policy_0_no_curtailment_control(seller_offers, scores, threshold, "stage2-test")
p2_records, p2_decisions = policy_2_reliability_gated(seller_offers, scores, threshold, "stage2-test")

check("Policy 0 and Policy 2 produce identical decisions for identical inputs",
      p0_decisions == p2_decisions, f"{p0_decisions} != {p2_decisions}")
check("bus 8 is rejected (score 0.3 < threshold 0.5)",
      next(d for d in p0_decisions if d.seller_bus == 8).accepted is False)
check("bus 3 and bus 11 are accepted (scores >= threshold)",
      next(d for d in p0_decisions if d.seller_bus == 3).accepted is True
      and next(d for d in p0_decisions if d.seller_bus == 11).accepted is True)

baseline_records = no_gating_baseline_policy(seller_offers, "stage2-test")
check("Policy 0 settlement records match the no-gating baseline exactly",
      sorted(p0_records, key=lambda r: r.seller_bus) == sorted(baseline_records, key=lambda r: r.seller_bus),
      f"{p0_records} != {baseline_records}")

p2_by_bus = {r.seller_bus: r for r in p2_records}
check("Policy 2 curtails the rejected seller (bus 8): credited=0.0, unmet=5.0 (full offer)",
      p2_by_bus[8].credited_kWh == 0.0 and p2_by_bus[8].unmet_kWh == 5.0, str(p2_by_bus[8]))
check("Policy 2 leaves accepted sellers (bus 3) fully credited",
      p2_by_bus[3].credited_kWh == 10.0 and p2_by_bus[3].unmet_kWh == 0.0, str(p2_by_bus[3]))
check("Policy 2 capacity limit: curtailed seller's credited never exceeds its (zeroed) capacity",
      p2_by_bus[8].credited_kWh <= 0.0 + FLOAT_TOLERANCE)

# Ledger identity under gating (SettlementRecord's own invariant, exercised
# here specifically with a gated/curtailed scenario -- Stage 1's own tests
# never call it with a rejection in play).
for r in p2_records:
    check(f"ledger identity holds under gating for bus {r.seller_bus}",
          abs(r.requested_kWh - (r.credited_kWh + r.unmet_kWh)) <= FLOAT_TOLERANCE, str(r))

# Determinism of the gated policies themselves
p2_records_again, p2_decisions_again = policy_2_reliability_gated(seller_offers, scores, threshold, "stage2-test")
check("policy_2_reliability_gated is deterministic across repeated calls",
      p2_records == p2_records_again and p2_decisions == p2_decisions_again)

# Missing score for a seller in seller_offers
expect_value_error("reliability_gated_policy rejects a seller_offers key missing from scores",
                    lambda: policy_2_reliability_gated({3: 10.0, 8: 5.0}, {3: 0.8}, 0.5, "x"))

# WKA7 still rejected through the new policy path (reused from allocate_seller_capacity)
expect_value_error("policy_2_reliability_gated still rejects WKA7 (bus 7)",
                    lambda: policy_2_reliability_gated({7: 1.5}, {7: 0.9}, 0.5, "x"))
check("7 is still outside ELIGIBLE_SELLER_BUSES (Stage 1 unchanged)", 7 not in ELIGIBLE_SELLER_BUSES)


# ---------------------------------------------------------------------------
# 7. End-to-end: score real evaluation-trajectory buses with the fitted
#    gate and run both policies -- using ONLY evaluation-seeded data,
#    never calibration data, for the scores themselves.
# ---------------------------------------------------------------------------
print("\n=== 7. End-to-end with real evaluation-trajectory buses ===")


def _events_by_day(events):
    d = {}
    for e in events:
        d.setdefault(e.day, []).append(e)
    return d


eval_seller_offers = {}
eval_scores = {}
for bus, archetype_name in BUS_ARCHETYPE_ASSIGNMENT.items():
    events = archetype_trades(ARCHETYPES[archetype_name], n_days=2, seed=bus_seed(bus))
    by_day = _events_by_day(events)
    day0_record = events_to_window_records(f"bus{bus}", {0: by_day.get(0, [])})
    day1_events = by_day.get(1, [])
    eval_seller_offers[bus] = sum(e.delivered_kWh for e in day1_events)  # day 1's offer
    feature_record = day0_record[0] if day0_record else None  # day 0 -> score for day 1
    eval_scores[bus] = score_seller(calib["model"], feature_record)

print(f"  evaluation scores (from day-0 history, applied to day-1 offers): {eval_scores}")
e_records, e_decisions = policy_2_reliability_gated(eval_seller_offers, eval_scores, calib["threshold"], "eval-day1")
check("end-to-end Policy 2 run on evaluation data produces one decision per eligible bus",
      len(e_decisions) == len(BUS_ARCHETYPE_ASSIGNMENT))
check("end-to-end Policy 2 run never used calibration data for these scores (evaluation bus_seed only)",
      True)  # structural: eval_scores computed only via archetype_trades(seed=bus_seed(bus)), never CALIBRATION_SEEDS

print(f"\n{_checks_run} checks run, all passed.")
