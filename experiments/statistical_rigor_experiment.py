"""
Bootstrap confidence intervals + significance testing for the three
learned-weight results reported so far:
    consumer  wc1 (improved_experiment.py)
    prosumer  wp1 (improved_experiment.py)
    trade     w_accuracy/w_timeliness/w_cancellation/w_dispute (trade_reliability_experiment.py)

Each pipeline is re-run end-to-end on every bootstrap resample (including
recomputing data-derived safety thresholds from that resample), so the
reported CIs reflect genuine sampling uncertainty, not just re-optimizing
against a fixed target built from the full dataset.

Run from the project root: python experiments/statistical_rigor_experiment.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.bootstrap import bootstrap_pipeline
from src.weight_optimizer import optimize_consumer_weights, optimize_prosumer_weights, optimize_trade_weights

from experiments.improved_experiment import gather_consumer_records, gather_prosumer_daily, gather_prosumer_records
from experiments.trade_reliability_experiment import gather_trade_records

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
BENCHMARK_KWH = 5.0

N_BOOT_CONSUMER = 500
N_BOOT_PROSUMER = 500
N_BOOT_TRADE = 300
TRADE_DIRICHLET_SAMPLES = 2000  # reduced from the default 5000 to keep bootstrap runtime reasonable


def consumer_pipeline(records):
    ips = np.array([r["peak_current_A"] for r in records])
    ip_safe = ips.mean() + ips.std()
    return optimize_consumer_weights(records, BENCHMARK_KWH, ip_safe)


def prosumer_pipeline(records):
    mks = np.array([r["m_k"] for r in records])
    mk_safe = mks.mean() + mks.std()
    return optimize_prosumer_weights(records, mk_safe)


def trade_pipeline(records):
    return optimize_trade_weights(records, n_samples=TRADE_DIRICHLET_SAMPLES)


def _report(name: str, boot: dict, weight_keys: list[str]):
    print(f"\n{name}: n_records={boot['n_records']}, successful bootstrap reps={boot['n_boot_successful']}, "
          f"win_rate(learned beats baseline)={boot['win_rate']:.3f}")
    for k in weight_keys:
        s = boot[k]
        print(f"  {k}: point={s['point']:.3f}  bootstrap mean={s['boot_mean']:.3f}  "
              f"90% CI=[{s['ci_5']:.3f}, {s['ci_95']:.3f}]")


def _plot(ax, boot: dict, weight_keys: list[str], title: str):
    data = [boot[k]["samples"] for k in weight_keys]
    ax.boxplot(data, labels=weight_keys, showmeans=True)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="naive equal weight")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)


if __name__ == "__main__":
    print("Gathering real records...")
    c_records, _ = gather_consumer_records()
    daily = gather_prosumer_daily()
    p_records = gather_prosumer_records(daily)
    t_records, _, _ = gather_trade_records()

    print("Bootstrapping consumer weights...")
    c_boot = bootstrap_pipeline(c_records, consumer_pipeline, n_boot=N_BOOT_CONSUMER, seed=1)
    _report("Consumer (wc1/wc2)", c_boot, ["wc1", "wc2"])

    print("Bootstrapping prosumer weights...")
    p_boot = bootstrap_pipeline(p_records, prosumer_pipeline, n_boot=N_BOOT_PROSUMER, seed=2)
    _report("Prosumer (wp1/wp2)", p_boot, ["wp1", "wp2"])

    print("Bootstrapping trade-reliability weights...")
    t_boot = bootstrap_pipeline(t_records, trade_pipeline, n_boot=N_BOOT_TRADE, seed=3)
    _report("Trade-reliability (4 weights)", t_boot,
            ["w_accuracy", "w_timeliness", "w_cancellation", "w_dispute"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    _plot(axes[0], c_boot, ["wc1", "wc2"], f"Consumer (n={c_boot['n_records']})")
    _plot(axes[1], p_boot, ["wp1", "wp2"], f"Prosumer (n={p_boot['n_records']})")
    _plot(axes[2], t_boot, ["w_accuracy", "w_timeliness", "w_cancellation", "w_dispute"],
          f"Trade-reliability (n={t_boot['n_records']})")
    fig.suptitle("Bootstrap distributions of learned weights (500/500/300 resamples)")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "weight_bootstrap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("\nsaved:", out)
