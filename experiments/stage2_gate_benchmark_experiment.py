"""
Stage 2 benchmark: evaluates the calibrated RF gate's underlying
next-day-prediction task AND the persistence baseline -- reusing the
EXACT persistence definition from src/reliability_prediction.py's
evaluate_candidates (predict next_label = today's own label, no fitting)
-- on the SAME held-out evaluation trajectories.

Neither the RF model nor its threshold is touched here: both come from
src.reliability_gate.run_calibration(), already fit and calibrated
entirely on calibration-seed (101-105) data. The evaluation trajectories
below are generated only via src.p2p_allocation.bus_seed (50000 +
bus_index) -- a seed range confirmed disjoint from the calibration seeds
-- so nothing here feeds evaluation data back into fitting or threshold
selection.

Narrowly scoped and standalone: does not modify
src/reliability_prediction.py or any frozen Stage 1 code. Reuses
_safe_auc directly from src/reliability_prediction.py rather than
reimplementing the same single-class guard.

Run from the project root: python experiments/stage2_gate_benchmark_experiment.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.trade_simulator import archetype_trades, ARCHETYPES
from src.p2p_allocation import BUS_ARCHETYPE_ASSIGNMENT, ELIGIBLE_SELLER_BUSES, bus_seed
from src.reliability_prediction import (
    events_to_window_records, to_frame, build_lagged_pairs, FEATURE_COLS, _safe_auc,
)
from src.reliability_gate import run_calibration, positive_class_column, CALIBRATION_SEEDS

EVAL_N_DAYS = 30


def _events_by_day(events: list) -> dict[int, list]:
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e.day, []).append(e)
    return by_day


def build_evaluation_pairs() -> "pd.DataFrame":
    """The 8 eligible CIGRE buses' full synthetic trajectories, each
    generated via bus_seed(bus) = 50000 + bus_index -- never a
    CALIBRATION_SEEDS value. This is the held-out evaluation population;
    nothing above this function's call site in the whole Stage 2 pipeline
    (fitting, calibration) ever touches it."""
    all_records = []
    for bus in ELIGIBLE_SELLER_BUSES:
        archetype_name = BUS_ARCHETYPE_ASSIGNMENT[bus]
        events = archetype_trades(ARCHETYPES[archetype_name], EVAL_N_DAYS, seed=bus_seed(bus))
        all_records += events_to_window_records(f"bus{bus}", _events_by_day(events))
    df = to_frame(all_records)
    return build_lagged_pairs(df)


if __name__ == "__main__":
    print("Fitting and calibrating the RF gate on calibration seeds only "
          f"({CALIBRATION_SEEDS}) -- unchanged from the existing calibration protocol.")
    calib = run_calibration()
    model, threshold = calib["model"], calib["threshold"]
    print(f"Calibrated threshold = {threshold:.6f} "
          f"(Youden's J = {calib['youdens_j']:.6f} on threshold_select -- "
          f"an IN-SAMPLE property of the calibration procedure, computed on the same "
          f"135 rows the threshold was chosen to perform well on. NOT reported here, "
          f"or anywhere, as independent predictive performance.)")

    eval_pairs = build_evaluation_pairs()
    eval_seeds_used = sorted({bus_seed(b) for b in ELIGIBLE_SELLER_BUSES})
    print(f"\nEvaluation population: {len(eval_pairs)} lagged pairs across "
          f"{eval_pairs['seller'].nunique()} buses: {sorted(eval_pairs['seller'].unique())}")
    print(f"Evaluation seeds used: {eval_seeds_used} -- disjoint from calibration seeds "
          f"{CALIBRATION_SEEDS} and never used to fit the RF or select its threshold.")

    y_true = eval_pairs["next_label"].to_numpy()
    label_prevalence = float(y_true.mean())
    print(f"\nnext_label prevalence on evaluation data: {label_prevalence:.4f} (n={len(y_true)})")

    col = positive_class_column(model)
    X = eval_pairs[FEATURE_COLS].to_numpy()
    rf_score = model.predict_proba(X)[:, col]
    rf_pred_at_threshold = (rf_score >= threshold).astype(int)
    rf_accuracy = float(np.mean(rf_pred_at_threshold == y_true))
    rf_auc = _safe_auc(y_true, rf_score)

    # Persistence baseline, EXACT Phase A definition reused
    # (src/reliability_prediction.py evaluate_candidates, lines ~154-156):
    # predict next_label = this day's own label. No fitting at all.
    persistence_pred = eval_pairs["label"].to_numpy()
    persistence_accuracy = float(np.mean(persistence_pred == y_true))
    persistence_auc = _safe_auc(y_true, persistence_pred.astype(float))

    print(f"\n=== RF gate (calibrated threshold={threshold:.6f}, applied to held-out evaluation data) ===")
    print(f"  n={len(y_true)}, accuracy={rf_accuracy:.4f}, "
          f"auc={'undefined (single class)' if rf_auc is None else f'{rf_auc:.4f}'}")

    print(f"\n=== Persistence baseline (Phase A definition reused, same held-out evaluation data) ===")
    print(f"  n={len(y_true)}, accuracy={persistence_accuracy:.4f}, "
          f"auc={'undefined (single class)' if persistence_auc is None else f'{persistence_auc:.4f}'}")

    print(
        "\nLimitations, stated plainly:\n"
        "- These 8 evaluation buses draw from only 3 underlying archetype behavioral\n"
        "  profiles (reliable/flaky/strategic_canceller) -- NOT 8 independent processes.\n"
        "  This is the same 'effective n is closer to 3' caveat already documented for\n"
        "  Phase A (REVIEW_PHASE_A_B_METHODOLOGY.md Sec. 1.6), now applying to this\n"
        "  evaluation population as well -- do not read n=8 (or the pooled row count\n"
        "  above) as 8 independent trials.\n"
        "- This is a synthetic, controlled-condition comparison only. It is not evidence\n"
        "  of real-world predictive validity -- Phase A's real-data run was already found\n"
        "  inconclusive (RESULTS_PHASE_A_B.md) and is not used here.\n"
        "- The RF gate's accuracy above uses the calibrated threshold from calibration-seed\n"
        "  data; it is a genuinely held-out evaluation of that fixed threshold, but a single\n"
        "  evaluation draw, not a sweep -- the {0.3,0.4,0.5,0.6,0.7} sensitivity sweep\n"
        "  required by the spec remains a tracked, unimplemented Stage 4 requirement."
    )
