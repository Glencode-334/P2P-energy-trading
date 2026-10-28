"""
Phase A: predictive-validity experiment for the trade-reliability mechanism.

Answers one question only: given a seller's past day-window indicators, how
well can we predict whether their NEXT day-window will be "good"? Run
separately on:

  1) Synthetic archetypes (reliable/flaky/strategic_canceller, 30 days each,
     src/trade_simulator.py) -- tests whether the method works at all under
     known, controlled ground truth. 3 independent seller identities only;
     do NOT read this as evidence about real-world predictive validity.
  2) Real-grounded data (5 house-complex buses, 7 real days, filtered to
     buses with >=10 trade events -- same filter the rest of the project
     uses), which is the only real-world evidence available. n is tiny
     (confirmed below); treat conclusions accordingly.

No synthetic records are added beyond what trade_simulator.py already
generates for its existing archetype/real-grounded demos. A separate,
clearly labeled multi-seed robustness check is included for the synthetic
side only (repeated draws of the SAME documented generative process, not new
scenarios) -- this is the "smallest defensible improvement" for the n=3
synthetic-identity limitation; it is not applied to real data, which cannot
be synthesized without ceasing to be real-world evidence.

Run from the project root: python experiments/reliability_prediction_experiment.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_prosumer_network, build_house_complex_profiles
from src.trade_simulator import hourly_export_by_bus, real_grounded_trades, archetype_trades, ARCHETYPES
from src.reliability_prediction import (
    events_to_window_records, to_frame, build_lagged_pairs, time_based_split, evaluate_candidates,
    GOOD_DAY_ACCURACY_THRESHOLD, TRAIN_FRACTION,
)

HOUSE_BUSES = [3, 7, 8, 10, 11]
MIN_TRADE_EVENTS = 10
N_ARCHETYPE_DAYS = 30


def _events_by_day(events: list) -> dict[int, list]:
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e.day, []).append(e)
    return by_day


def run_synthetic(seed: int = 0) -> dict:
    all_records = []
    for name, archetype in ARCHETYPES.items():
        events = archetype_trades(archetype, N_ARCHETYPE_DAYS, seed=seed)
        all_records += events_to_window_records(name, _events_by_day(events))
    df = to_frame(all_records)
    pairs = build_lagged_pairs(df)
    train, test = time_based_split(pairs, TRAIN_FRACTION)
    return evaluate_candidates(train, test), df


def run_synthetic_multiseed(seeds: list[int]) -> list[dict]:
    """Robustness check: same generative process (src/trade_simulator.py),
    multiple independent random draws. Not new scenarios -- same archetypes,
    same n_days, same code path, different seed."""
    return [run_synthetic(seed=s)[0] for s in seeds]


def run_real() -> dict:
    net = load_prosumer_network()
    prof = build_house_complex_profiles(net)
    prof = prof[prof["bus"].isin(HOUSE_BUSES)]
    hourly = hourly_export_by_bus(prof)
    events_by_bus = real_grounded_trades(hourly)

    dropped = {b: len(ev) for b, ev in events_by_bus.items() if len(ev) < MIN_TRADE_EVENTS}
    events_by_bus = {b: ev for b, ev in events_by_bus.items() if len(ev) >= MIN_TRADE_EVENTS}
    print(f"Real data: kept buses {list(events_by_bus)}, dropped (insufficient volume) {dropped}")

    all_records = []
    for bus, events in events_by_bus.items():
        all_records += events_to_window_records(f"bus{bus}", _events_by_day(events))
    df = to_frame(all_records)
    pairs = build_lagged_pairs(df)
    train, test = time_based_split(pairs, TRAIN_FRACTION)
    return evaluate_candidates(train, test), df, pairs


def _print_results(label: str, results: dict):
    print(f"\n=== {label} ===")
    print(f"n_train={results['n_train']}, n_test={results['n_test']}, "
          f"train_label_balance={results['train_label_balance']}, test_label_balance={results['test_label_balance']}")
    if "warning" in results:
        print("WARNING:", results["warning"])
        return
    for name, r in results["candidates"].items():
        if "skipped" in r:
            print(f"  {name}: SKIPPED ({r['skipped']})")
            continue
        auc_str = f"{r['auc']:.3f}" if r["auc"] is not None else "undefined (single class in test)"
        print(f"  {name}: n_test={r['n_test']}, accuracy={r['accuracy']:.3f}, auc={auc_str}, "
              f"pred={r['predictions']}, actual={r['actual']}")


if __name__ == "__main__":
    print(f"Label definition: GOOD day-window iff cancellation_rate==0 and accuracy>={GOOD_DAY_ACCURACY_THRESHOLD}")
    print(f"Split: per-seller chronological, train_fraction={TRAIN_FRACTION}")

    synth_results, synth_df = run_synthetic(seed=0)
    print(f"\nSynthetic day-windows by seller:\n{synth_df.groupby('seller').size()}")
    _print_results("SYNTHETIC ARCHETYPES (seed=0) -- construct validation only, not real-world evidence", synth_results)

    multiseed = run_synthetic_multiseed(seeds=[0, 1, 2, 3, 4])
    print("\n=== SYNTHETIC ROBUSTNESS (5 independent seeds of the same generative process) ===")
    for name in ["equal_weight_score", "learned_weight_score", "persistence_baseline",
                 "logistic_regression", "random_forest"]:
        accs = [r["candidates"][name]["accuracy"] for r in multiseed
                if name in r["candidates"] and "skipped" not in r["candidates"][name]]
        if accs:
            print(f"  {name}: accuracy mean={np.mean(accs):.3f}, std={np.std(accs):.3f}, n_seeds={len(accs)}")
        else:
            print(f"  {name}: skipped in all seeds")

    real_results, real_df, real_pairs = run_real()
    print(f"\nReal day-windows by seller:\n{real_df.groupby('seller').size()}")
    print(f"Real lagged transitions available: {len(real_pairs)} (this is the true n for this evaluation)")
    _print_results("REAL-GROUNDED DATA -- the only real-world evidence here; n is tiny, read accordingly", real_results)
