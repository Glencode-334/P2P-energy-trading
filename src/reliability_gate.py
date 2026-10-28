"""
Stage 2: the reliability gate -- RandomForest-based scoring and Youden's-J
threshold calibration. See P2P_ALLOCATION_MODEL_SPEC.md (Revision 4) Sec. 7
and the approved Stage 2 decisions (primary=RandomForest, benchmark=
persistence baseline reported separately, tie-break=highest tied
threshold, single-class/missing-history/invalid-score all raise explicit
errors).

Reuses src.reliability_prediction's existing data-generation and
lagged-feature functions unchanged (events_to_window_records, to_frame,
build_lagged_pairs, time_based_split, FEATURE_COLS, TRAIN_FRACTION) --
nothing here duplicates that logic, only composes it differently: pooling
across multiple calibration SEEDS (101-105) instead of the single seed
src.reliability_prediction.run_synthetic uses.

Three data populations, kept distinct throughout (never merged, never
reused across roles):
  - calibration pairs (seeds 101-105)   -> split into:
      - fit_train          (model fitting)
      - threshold_select   (Youden's J threshold calibration)
  - evaluation trajectories (bus_seed = 50000 + bus_index, src.p2p_allocation)
      -> NEVER touched by anything in this module; the gate this module
         produces is applied to evaluation data by the Stage 2 policy
         functions in src/p2p_allocation.py, not here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve

from src.trade_simulator import archetype_trades, ARCHETYPES
from src.reliability_prediction import (
    events_to_window_records, to_frame, build_lagged_pairs, time_based_split,
    FEATURE_COLS, TRAIN_FRACTION,
)

# Approved calibration seeds (P2P_ALLOCATION_MODEL_SPEC.md Rev. 4 Sec. 6/7).
# Unchanged: the split inspection found a bounded, already-documented
# dependence (cross-archetype RNG coupling within one seed), not a defect
# requiring a different seed set -- see the Stage 2 report.
CALIBRATION_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
CALIBRATION_N_DAYS = 30

# Same RandomForest hyperparameters already validated in Phase A
# (src/reliability_prediction.py's evaluate_candidates), reused rather than
# re-chosen, for consistency with the already-reported evidence.
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 3
RF_RANDOM_STATE = 0

YOUDENS_J_TOLERANCE = 1e-9


def _events_by_day(events: list) -> dict[int, list]:
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e.day, []).append(e)
    return by_day


def build_calibration_pairs(seeds: tuple[int, ...] = CALIBRATION_SEEDS,
                             n_days: int = CALIBRATION_N_DAYS) -> pd.DataFrame:
    """Pools all 3 archetypes x each calibration seed into one lagged-pairs
    DataFrame. Each (archetype, seed) combination is its own 'seller' group
    (e.g. 'reliable_seed101'), extending -- not modifying -- the pooling
    convention src.reliability_prediction.run_synthetic already uses for a
    single seed. Calls archetype_trades/events_to_window_records/to_frame/
    build_lagged_pairs exactly as they already exist."""
    all_records = []
    for seed in seeds:
        for name, archetype in ARCHETYPES.items():
            events = archetype_trades(archetype, n_days, seed=seed)
            all_records += events_to_window_records(f"{name}_seed{seed}", _events_by_day(events))
    df = to_frame(all_records)
    return build_lagged_pairs(df)


def split_calibration_data(pairs: pd.DataFrame, train_fraction: float = TRAIN_FRACTION
                            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model-fitting data vs. threshold-selection data, both drawn only from
    calibration seeds. Reuses time_based_split unchanged -- see the Stage 2
    report for the row-level leakage and cross-group dependence assessment
    of applying it to this pooled, multi-seed population."""
    return time_based_split(pairs, train_fraction)


def fit_reliability_gate(fit_train: pd.DataFrame) -> RandomForestClassifier:
    """Fits the primary gate (RandomForestClassifier) on fit_train only.
    Raises if fit_train's next_label has fewer than 2 classes -- cannot
    fit a classifier, and silently proceeding would be worse than failing."""
    if fit_train["next_label"].nunique() < 2:
        raise ValueError(
            f"fit_train has only one class in next_label (n={len(fit_train)}) -- cannot fit a classifier"
        )
    X = fit_train[FEATURE_COLS].to_numpy()
    y = fit_train["next_label"].to_numpy()
    model = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
                                    random_state=RF_RANDOM_STATE)
    model.fit(X, y)
    return model


def select_youdens_threshold(y_true, y_score, tolerance: float = YOUDENS_J_TOLERANCE) -> dict:
    """Pure Youden's-J threshold selection on arrays (no model, no
    DataFrame) -- kept separate from calibrate_threshold so the
    tie-breaking rule can be tested directly with hand-constructed arrays.

    Raises ValueError if y_true has fewer than 2 classes (Youden's J is
    undefined) rather than defaulting to 0.5. sklearn.roc_curve's sentinel
    `inf` first threshold is filtered out before the argmax (confirmed via
    inspection: roc_curve always prepends inf as a non-achievable
    decision point, which must never be selected as a gating threshold).

    Tie-break (approved decision #4): among thresholds whose Youden's J is
    within `tolerance` of the maximum, choose the HIGHEST threshold -- a
    documented, conservative convention (stricter gating under ambiguity).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(set(y_true.tolist())) < 2:
        raise ValueError(
            f"Youden's J is undefined: y_true contains only one class (n={len(y_true)}) -- "
            f"refusing to silently fall back to a default threshold"
        )
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    finite_mask = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[finite_mask], tpr[finite_mask], thresholds[finite_mask]
    if len(thresholds) == 0:
        raise ValueError("no finite candidate thresholds returned by roc_curve")

    j = tpr - fpr
    max_j = float(j.max())
    tied = thresholds[j >= max_j - tolerance]
    chosen = float(tied.max())
    return {"threshold": chosen, "youdens_j": max_j, "n_tied": int(len(tied))}


def positive_class_column(model) -> int:
    """Locates the column of model.predict_proba's output that corresponds
    to class label 1 ("good"), instead of assuming it's always column 1.
    sklearn sorts a fitted classifier's classes_ ascending, and the only
    label values ever produced by events_to_window_records are {0, 1}, so
    this is currently always column 1 in practice -- but that must be
    verified, not assumed, since nothing prevents a future refactor or a
    differently-labeled model from breaking that assumption silently.

    Raises ValueError if class label 1 is absent from model.classes_, or
    if classes_ is otherwise malformed (e.g. label 1 appears more than
    once, which would indicate a corrupted model)."""
    classes = list(model.classes_)
    matches = [i for i, c in enumerate(classes) if c == 1]
    if len(matches) == 0:
        raise ValueError(f"model.classes_ does not contain the positive class label 1: {classes}")
    if len(matches) > 1:
        raise ValueError(f"model.classes_ contains class label 1 more than once (malformed model): {classes}")
    return matches[0]


def calibrate_threshold(model: RandomForestClassifier, threshold_select: pd.DataFrame,
                         tolerance: float = YOUDENS_J_TOLERANCE) -> dict:
    """Scores threshold_select with the already-fitted model and selects
    the Youden's-J threshold. Raises if threshold_select's next_label has
    fewer than 2 classes, before ever calling the model (an explicit,
    earlier check with a clearer message than the one inside
    select_youdens_threshold, though that one would also catch it).

    IMPORTANT: the returned `youdens_j` is computed on threshold_select --
    the SAME data the threshold was chosen to perform well on. It is an
    in-sample property of the calibration procedure, not an independent
    measure of predictive performance. See
    experiments/stage2_gate_benchmark_experiment.py for an evaluation on
    genuinely held-out data."""
    if threshold_select["next_label"].nunique() < 2:
        raise ValueError(
            f"threshold-selection data has only one class in next_label (n={len(threshold_select)}) -- "
            f"Youden's J is undefined; refusing to silently fall back to 0.5"
        )
    X = threshold_select[FEATURE_COLS].to_numpy()
    y_true = threshold_select["next_label"].to_numpy()
    col = positive_class_column(model)
    y_score = model.predict_proba(X)[:, col]
    result = select_youdens_threshold(y_true, y_score, tolerance)
    result.update({"n_threshold_selection": int(len(y_true)), "label_balance": float(y_true.mean())})
    return result


def run_calibration(seeds: tuple[int, ...] = CALIBRATION_SEEDS, train_fraction: float = TRAIN_FRACTION,
                     tolerance: float = YOUDENS_J_TOLERANCE) -> dict:
    """End-to-end calibration: build pooled calibration pairs -> split into
    fit_train/threshold_select -> fit RF on fit_train -> calibrate
    threshold on threshold_select. Returns every intermediate population
    distinctly (never merged) so calling code and logs can show exactly
    which rows played which role."""
    pairs = build_calibration_pairs(seeds)
    fit_train, threshold_select = split_calibration_data(pairs, train_fraction)
    model = fit_reliability_gate(fit_train)
    calib = calibrate_threshold(model, threshold_select, tolerance)
    return {
        "model": model,
        "calibration_pairs": pairs,
        "fit_train": fit_train,
        "threshold_select": threshold_select,
        **calib,
    }


def _validate_score(score: float) -> None:
    if not math.isfinite(score):
        raise ValueError(f"score must be finite, got {score}")
    if score < 0.0 or score > 1.0:
        raise ValueError(f"score must be in [0, 1], got {score}")


def _extract_features(feature_record) -> list[float]:
    """Pulls the 4 FEATURE_COLS out of feature_record and validates each
    one explicitly, BEFORE the model ever sees them -- raising a clear
    ValueError for a missing key/attribute, a non-numeric value, or a
    non-finite (NaN/+-inf) value, rather than letting a KeyError,
    AttributeError, or sklearn-internal error type leak through
    (previously found: a missing dict key raised KeyError and a missing
    attribute raised AttributeError, neither of which callers expecting
    this module's usual ValueError contract would catch)."""
    values = []
    for col in FEATURE_COLS:
        if isinstance(feature_record, dict):
            if col not in feature_record:
                raise ValueError(f"feature_record is missing required key '{col}'")
            raw = feature_record[col]
        else:
            if not hasattr(feature_record, col):
                raise ValueError(f"feature_record is missing required attribute '{col}'")
            raw = getattr(feature_record, col)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"feature '{col}' must be numeric, got {raw!r}")
        if not math.isfinite(value):
            raise ValueError(f"feature '{col}' must be finite, got {value}")
        values.append(value)
    return values


def score_seller(model: RandomForestClassifier, feature_record) -> float:
    """Scores one seller's most recent prior-day window. feature_record is
    a src.reliability_prediction.SellerWindowRecord (or any object/dict
    exposing the 4 FEATURE_COLS attributes/keys) describing day T-1, used
    to predict day T's P(good).

    Raises ValueError if feature_record is None -- missing required seller
    history is an explicit error, never a guessed accept/reject (approved
    decision #6) -- or if any individual feature is missing, non-numeric,
    or non-finite (_extract_features)."""
    if feature_record is None:
        raise ValueError("missing required seller history -- cannot score a seller with no prior-day window")
    x = _extract_features(feature_record)
    col = positive_class_column(model)
    score = float(model.predict_proba([x])[:, col][0])
    _validate_score(score)
    return score
