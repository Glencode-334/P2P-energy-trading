"""
Phase A: predictive validity of the trade-reliability mechanism.

Question this answers: can a seller's PAST trade-reliability indicators
predict whether their NEXT window will be a "good" one? This is distinct
from (and must not be confused with) the archetype-separation result in
trade_reliability_experiment.py, which only shows the score ranks known-good
vs. known-bad sellers correctly within the same window it's computed from --
it says nothing about forecasting a seller's future behavior from their past.

Label (defined independently of any weighted-combination score under test,
so the label isn't circular with the "equal-weight"/"learned-weight"
candidates): a day-window is GOOD (1) iff cancellation_rate == 0 AND
accuracy >= GOOD_DAY_ACCURACY_THRESHOLD. Fixed before any model was fit or
any result was seen.

Every candidate is evaluated on a time-based, per-seller train/test split
(train = seller's earlier days, test = seller's later days) -- never a
random row-level split, since day-windows from the same seller are
autocorrelated and a random split would leak a seller's own future
statistics into its own training fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.trade_reliability import TradeWeights, window_reliability_score
from src.weight_optimizer import optimize_trade_weights

GOOD_DAY_ACCURACY_THRESHOLD = 0.9
TRAIN_FRACTION = 0.7
FEATURE_COLS = ["accuracy", "timeliness", "cancellation_rate", "dispute_rate"]


@dataclass
class SellerWindowRecord:
    seller: str
    day: int
    accuracy: float
    timeliness: float
    cancellation_rate: float
    dispute_rate: float
    label: int  # whether THIS day's window counts as "good"


def events_to_window_records(seller: str, events_by_day: dict[int, list]) -> list[SellerWindowRecord]:
    """events_by_day: {day_index: [TradeEvent, ...]}. One record per day that
    has at least one event (days with zero events are not fabricated)."""
    records = []
    for day in sorted(events_by_day):
        day_events = events_by_day[day]
        if not day_events:
            continue
        stats = window_reliability_score(day_events, TradeWeights())  # weights don't affect the 4 components
        label = int(stats["cancellation_rate"] == 0.0 and stats["accuracy"] >= GOOD_DAY_ACCURACY_THRESHOLD)
        records.append(SellerWindowRecord(seller, day, stats["accuracy"], stats["timeliness"],
                                           stats["cancellation_rate"], stats["dispute_rate"], label))
    return records


def to_frame(records: list[SellerWindowRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in records])


def build_lagged_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """For each seller, pair day d's features with day d+1's label. Returns
    one row per (seller, d) with columns FEATURE_COLS (from day d) + 'next_label'
    (from day d+1) + 'seller' + 'day'. Requires consecutive day indices;
    non-consecutive gaps (a day with zero qualifying events) are skipped
    rather than bridged, since bridging would invent a transition that
    wasn't observed."""
    rows = []
    for seller, g in df.groupby("seller"):
        g = g.sort_values("day").reset_index(drop=True)
        for i in range(len(g) - 1):
            if g.loc[i + 1, "day"] != g.loc[i, "day"] + 1:
                continue  # gap -- don't pretend this is a 1-day transition
            row = {c: g.loc[i, c] for c in FEATURE_COLS}
            row["seller"] = seller
            row["day"] = g.loc[i, "day"]
            row["label"] = g.loc[i, "label"]          # this day's own label (for the persistence baseline)
            row["next_label"] = g.loc[i + 1, "label"]  # what we're predicting
            rows.append(row)
    return pd.DataFrame(rows)


def time_based_split(pairs: pd.DataFrame, train_fraction: float = TRAIN_FRACTION) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-seller chronological split: first train_fraction of each seller's
    transitions -> train, remainder -> test. A seller contributing only 1
    transition goes entirely to train (nothing to test for that seller)."""
    train_parts, test_parts = [], []
    for seller, g in pairs.groupby("seller"):
        g = g.sort_values("day").reset_index(drop=True)
        n_train = max(1, int(np.floor(len(g) * train_fraction)))
        train_parts.append(g.iloc[:n_train])
        if n_train < len(g):
            test_parts.append(g.iloc[n_train:])
    train = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame(columns=pairs.columns)
    test = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=pairs.columns)
    return train, test


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    if len(set(y_true.tolist())) < 2:
        return None  # undefined -- only one class present in this test set
    return float(roc_auc_score(y_true, y_score))


def evaluate_candidates(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fits every candidate on TRAIN ONLY (including re-learning trade
    weights on train only -- the project's existing optimize_trade_weights
    is normally fit on the full real dataset, which would leak into this
    evaluation if reused as-is), then scores on TEST. Returns per-candidate
    metrics plus the raw test predictions for transparency at this sample size.
    """
    results = {"n_train": len(train), "n_test": len(test),
               "train_label_balance": train["next_label"].mean() if len(train) else None,
               "test_label_balance": test["next_label"].mean() if len(test) else None}

    if len(test) == 0:
        results["candidates"] = {}
        results["warning"] = "No test transitions available after the time-based split -- cannot evaluate."
        return results

    y_test = test["next_label"].to_numpy()
    candidates = {}

    # 1) Equal-weight score (threshold at 0.5), using the CURRENT day's own components as the score input.
    equal_score = (0.25 * test["accuracy"] + 0.25 * test["timeliness"]
                   + 0.25 * (1 - test["cancellation_rate"]) + 0.25 * (1 - test["dispute_rate"])).to_numpy()
    candidates["equal_weight_score"] = _score_candidate(equal_score, (equal_score >= 0.5).astype(int), y_test)

    # 2) Learned-weight score, weights fit on TRAIN transitions' own-day components only.
    train_component_records = [{"accuracy": r.accuracy, "timeliness": r.timeliness,
                                 "cancellation_rate": r.cancellation_rate, "dispute_rate": r.dispute_rate}
                                for r in train.itertuples()]
    if len(train_component_records) >= 2:
        learned = optimize_trade_weights(train_component_records)
        w = TradeWeights(learned["w_accuracy"], learned["w_timeliness"],
                          learned["w_cancellation"], learned["w_dispute"])
        learned_score = (w.w_accuracy * test["accuracy"] + w.w_timeliness * test["timeliness"]
                          + w.w_cancellation * (1 - test["cancellation_rate"])
                          + w.w_dispute * (1 - test["dispute_rate"])).to_numpy()
        candidates["learned_weight_score"] = _score_candidate(learned_score, (learned_score >= 0.5).astype(int), y_test)
        candidates["learned_weight_score"]["weights"] = learned
    else:
        candidates["learned_weight_score"] = {"skipped": "fewer than 2 training transitions"}

    # 3) Persistence baseline: predict next_label = this day's own label.
    persisted = test["label"].to_numpy()
    candidates["persistence_baseline"] = _score_candidate(persisted.astype(float), persisted, y_test)

    # 4) Logistic regression / 5) Random forest on the 4 raw indicators, fit on TRAIN only.
    if len(train) >= 4 and train["next_label"].nunique() == 2:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier

        X_train, y_train = train[FEATURE_COLS].to_numpy(), train["next_label"].to_numpy()
        X_test = test[FEATURE_COLS].to_numpy()

        lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        lr_prob = lr.predict_proba(X_test)[:, 1]
        candidates["logistic_regression"] = _score_candidate(lr_prob, (lr_prob >= 0.5).astype(int), y_test)

        rf = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=0).fit(X_train, y_train)
        rf_prob = rf.predict_proba(X_test)[:, 1]
        candidates["random_forest"] = _score_candidate(rf_prob, (rf_prob >= 0.5).astype(int), y_test)
    else:
        reason = (f"fewer than 4 training transitions (n={len(train)})" if len(train) < 4
                  else "training labels have only one class -- cannot fit a classifier")
        candidates["logistic_regression"] = {"skipped": reason}
        candidates["random_forest"] = {"skipped": reason}

    results["candidates"] = candidates
    return results


def _score_candidate(score: np.ndarray, pred: np.ndarray, y_test: np.ndarray) -> dict:
    accuracy = float(np.mean(pred == y_test))
    auc = _safe_auc(y_test, score)
    return {"n_test": int(len(y_test)), "accuracy": accuracy, "auc": auc,
            "predictions": pred.tolist(), "actual": y_test.tolist()}
