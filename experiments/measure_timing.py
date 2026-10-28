"""
Wall-clock timing of the weight-optimization and bootstrap procedures, for
the paper's Performance Analysis section. Data is gathered once (the
expensive part -- parsing the large Excel files) and reused across all
timed calls, so only the optimization/bootstrap computation itself is
measured, not I/O.

Run from the project root: python experiments/measure_timing.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.weight_optimizer import optimize_consumer_weights, optimize_prosumer_weights, optimize_trade_weights
from src.bootstrap import bootstrap_pipeline

from experiments.improved_experiment import gather_consumer_records, gather_prosumer_daily, gather_prosumer_records
from experiments.trade_reliability_experiment import gather_trade_records

BENCHMARK_KWH = 5.0


def timed(label, fn):
    t0 = time.perf_counter()
    result = fn()
    dt = time.perf_counter() - t0
    print(f"  {label:<45} {dt:8.3f} s")
    return result, dt


if __name__ == "__main__":
    print("Gathering data (not timed as 'computation' -- this is I/O, reported separately)...")
    t0 = time.perf_counter()
    c_records, _ = gather_consumer_records()
    daily = gather_prosumer_daily()
    p_records = gather_prosumer_records(daily)
    t_records, _, _ = gather_trade_records()
    io_time = time.perf_counter() - t0
    print(f"  data gathering (Excel parsing etc.)          {io_time:8.3f} s\n")

    print(f"n_records: consumer={len(c_records)}, prosumer={len(p_records)}, trade={len(t_records)}\n")

    print("Point-estimate weight optimization (single run, 101-point grid / Dirichlet search):")
    ips = np.array([r["peak_current_A"] for r in c_records])
    ip_safe = ips.mean() + ips.std()
    _, t_consumer_opt = timed("consumer (101-pt grid, n=%d)" % len(c_records),
                               lambda: optimize_consumer_weights(c_records, BENCHMARK_KWH, ip_safe))

    mks = np.array([r["m_k"] for r in p_records])
    mk_safe = mks.mean() + mks.std()
    _, t_prosumer_opt = timed("prosumer (101-pt grid, n=%d)" % len(p_records),
                               lambda: optimize_prosumer_weights(p_records, mk_safe))

    _, t_trade_opt = timed("trade-reliability (5000-sample Dirichlet, n=%d)" % len(t_records),
                            lambda: optimize_trade_weights(t_records))

    print("\nBootstrap robustness characterization (full pipeline per resample):")

    def consumer_pipeline(records):
        ips_ = np.array([r["peak_current_A"] for r in records])
        return optimize_consumer_weights(records, BENCHMARK_KWH, ips_.mean() + ips_.std())

    def prosumer_pipeline(records):
        mks_ = np.array([r["m_k"] for r in records])
        return optimize_prosumer_weights(records, mks_.mean() + mks_.std())

    def trade_pipeline(records):
        return optimize_trade_weights(records, n_samples=2000)

    _, t_consumer_boot = timed("consumer bootstrap (500 resamples)",
                                lambda: bootstrap_pipeline(c_records, consumer_pipeline, n_boot=500, seed=1))
    _, t_prosumer_boot = timed("prosumer bootstrap (500 resamples)",
                                lambda: bootstrap_pipeline(p_records, prosumer_pipeline, n_boot=500, seed=2))
    _, t_trade_boot = timed("trade-reliability bootstrap (300 resamples)",
                             lambda: bootstrap_pipeline(t_records, trade_pipeline, n_boot=300, seed=5))

    print(f"\nTotal point-estimate optimization time: {t_consumer_opt + t_prosumer_opt + t_trade_opt:.3f} s")
    print(f"Total bootstrap time: {t_consumer_boot + t_prosumer_boot + t_trade_boot:.3f} s")
    print("\n(All measured on a single commodity machine, single-threaded Python/NumPy, no GPU.)")
