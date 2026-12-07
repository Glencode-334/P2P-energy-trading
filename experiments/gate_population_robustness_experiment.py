"""
Gate robustness over 50 fresh synthetic seller populations.

The Stage 2 benchmark evaluates the frozen gate on one population (bus seeds
50000 + bus). Here the same frozen model and threshold are applied to 50
further populations, seeded 60000 + 1000*i + bus (disjoint from calibration
seeds 101-105 and from the Stage 2 population). Nothing is refitted.

All populations share the same three archetypes, so this measures stability
within the simulator, not real-world validity.

Run from the project root: python experiments/gate_population_robustness_experiment.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.p2p_allocation import BUS_ARCHETYPE_ASSIGNMENT, ELIGIBLE_SELLER_BUSES
from src.reliability_gate import positive_class_column, run_calibration
from src.reliability_prediction import FEATURE_COLS, build_lagged_pairs, events_to_window_records, to_frame
from src.trade_simulator import ARCHETYPES, archetype_trades

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
N_POPULATIONS = 50
SEED_BASE = 60000
N_DAYS = 30


def population_pairs(i: int):
    records = []
    for bus in ELIGIBLE_SELLER_BUSES:
        events = archetype_trades(ARCHETYPES[BUS_ARCHETYPE_ASSIGNMENT[bus]], N_DAYS, seed=SEED_BASE + 1000 * i + bus)
        by_day: dict[int, list] = {}
        for e in events:
            by_day.setdefault(e.day, []).append(e)
        records += events_to_window_records(f"bus{bus}", by_day)
    return build_lagged_pairs(to_frame(records))


def summary(x) -> dict:
    return {"mean": float(np.mean(x)), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}


if __name__ == "__main__":
    calib = run_calibration()
    model, threshold = calib["model"], calib["threshold"]
    col = positive_class_column(model)

    rows = []
    for i in range(N_POPULATIONS):
        p = population_pairs(i)
        y, persist = p["next_label"].to_numpy(), p["label"].to_numpy()
        s = model.predict_proba(p[FEATURE_COLS].to_numpy())[:, col]
        rows.append({"population": i,
                     "gate_auc": float(roc_auc_score(y, s)), "gate_accuracy": float(np.mean((s >= threshold) == y)),
                     "persistence_auc": float(roc_auc_score(y, persist)),
                     "persistence_accuracy": float(np.mean(persist == y))})

    keys = ["gate_auc", "gate_accuracy", "persistence_auc", "persistence_accuracy"]
    col_of = {k: np.array([r[k] for r in rows]) for k in keys}
    out = {
        "script_path": "experiments/gate_population_robustness_experiment.py",
        "seed_rule": "60000 + 1000*population + bus", "threshold": float(threshold), "n_populations": N_POPULATIONS,
        "summary": {k: summary(v) for k, v in col_of.items()},
        "auc_wins": int((col_of["gate_auc"] > col_of["persistence_auc"]).sum()),
        "accuracy_wins": int((col_of["gate_accuracy"] > col_of["persistence_accuracy"]).sum()),
        "accuracy_ties": int((col_of["gate_accuracy"] == col_of["persistence_accuracy"]).sum()),
        "limitation": "All populations come from the same three archetypes: stability within the simulator only.",
        "populations": rows,
    }
    path = os.path.join(RESULTS_DIR, "gate_population_robustness.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "populations"}, indent=1))
