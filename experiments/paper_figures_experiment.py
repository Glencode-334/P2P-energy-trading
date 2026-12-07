"""
Paper figures and household-level rank checks under the independent targets.

improved_experiment.py and statistical_rigor_experiment.py fit weights to the
original stress proxies, which reuse the score's own inputs. This script
redraws the corresponding paper figures against the measured voltage sag
(consumers) and the power-flow voltage impact (prosumers):
    results/measured_trajectories.png      bounded scores, learned weights
    results/measured_weight_curves.png     in-sample MSE vs. weight
    results/measured_weight_bootstrap.png  bootstrap of the learned weights
(The trade panel keeps its harm-index proxy: no independent outcome exists.)

It also reports rank agreement at participant level (one mean per household or
bus), next to the Spearman pooled over participant-days reported elsewhere,
because the pooled value mixes between- and within-household variation.

Run from the project root: python experiments/paper_figures_experiment.py (~5 min)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import experiments.improved_experiment as improved
from experiments.heldout_weight_validation_experiment import CONSUMER_KEYS, PROSUMER_KEYS, attach_voltage_impact
from experiments.network_position_experiment import score_variants, spearman, split_and_estimate
from experiments.statistical_rigor_experiment import _plot, trade_pipeline
from experiments.trade_reliability_experiment import gather_trade_records
from src.bootstrap import bootstrap_pipeline
from src.reputation_v2 import ConsumerParamsV2, ProsumerParamsV2, consumer_reputation_update_v2, prosumer_reputation_update_v2
from src.weight_optimizer import (
    _fit_1d, consumer_scores, fit_consumer_weights_measured, fit_drop_ref, fit_prosumer_weights_measured,
    measured_target, prosumer_scores,
)

RESULTS_DIR = improved.RESULTS_DIR
B = improved.BENCHMARK_KWH
GRID = np.linspace(0, 1, 101)


def levels(records, scores, keys, group_key) -> dict:
    y, _ = measured_target(records, keys)
    g, s = np.array([r[group_key] for r in records]), np.asarray(scores)
    ids = np.unique(g)
    return {"pooled": spearman(s, y), "n_records": len(y), "n_participants": len(ids),
            "participant_means": spearman([s[g == i].mean() for i in ids], [y[g == i].mean() for i in ids])}


def trajectories(profiles, daily, wc1, wp1):
    cp, pp = ConsumerParamsV2(wc1=wc1, wc2=1 - wc1), ProsumerParamsV2(wp1=wp1, wp2=1 - wp1)
    ch, ph = {}, {}
    for h, prof in profiles.items():
        r, ch[h] = 0.5, []
        for _, row in prof.daily.iterrows():
            _, r = consumer_reputation_update_v2(row["peak_current_A"], row["daily_energy_kWh"], B, r, cp)
            ch[h].append(r)
    reps = {b: 0.5 for b in sorted(daily["bus"].unique())}
    ph = {b: [] for b in reps}
    for _, grp in daily.groupby("date"):
        mk = {row.bus: row.EE * row.bus for row in grp.itertuples()}
        avg = sum(mk.values()) / len(mk)
        for row in grp.itertuples():
            _, reps[row.bus] = prosumer_reputation_update_v2(mk[row.bus], avg, row.EE, row.EI, reps[row.bus], pp)
            ph[row.bus].append(reps[row.bus])
    return ch, ph


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, name), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    c_rec, profiles = improved.gather_consumer_records()
    daily = improved.gather_prosumer_daily()
    p_rec, _ = attach_voltage_impact(improved.gather_prosumer_records(daily))

    cy, _ = measured_target(c_rec, CONSUMER_KEYS)
    py, _ = measured_target(p_rec, PROSUMER_KEYS)
    wc, _, _, cl = _fit_1d(lambda w: consumer_scores(c_rec, w, B), cy, GRID)
    wp, _, _, pl = _fit_1d(lambda w: prosumer_scores(p_rec, w), py, GRID)

    ch, ph = trajectories(profiles, daily, wc, wp)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for h, v in ch.items():
        ax[0].plot(v, marker="o", markersize=3, label=f"home {h} ({profiles[h].phase})")
    for b, v in ph.items():
        ax[1].plot(v, marker="o", markersize=4, label=f"bus {b}")
    for a, t, yl in ((ax[0], "Consumer: bounded terms + learned weights", "reputation $R_c$ (bounded)"),
                     (ax[1], "Prosumer: bounded terms + learned weights", "reputation $R_p$ (bounded)")):
        a.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        a.set(ylim=(-0.05, 1.05), xlabel="day", ylabel=yl, title=t)
        a.legend(fontsize=7)
    save(fig, "measured_trajectories.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, loss, w, n, t in ((ax[0], cl, wc, "wc", "Consumer: measured voltage sag"),
                             (ax[1], pl, wp, "wp", "Prosumer: power-flow voltage impact")):
        a.plot(GRID, loss)
        a.axvline(0.5, color="gray", linestyle=":", label="base paper (0.5)")
        a.axvline(w, color="red", linestyle="--", label=f"learned ({w:.2f})")
        a.set(xlabel=f"{n}1  ({n}2 = 1 - {n}1)", ylabel="in-sample MSE", title=t)
        a.legend(fontsize=8)
    save(fig, "measured_weight_curves.png")

    cb = bootstrap_pipeline(c_rec, lambda r: fit_consumer_weights_measured(r, B, CONSUMER_KEYS), n_boot=500, seed=11)
    pb = bootstrap_pipeline(p_rec, lambda r: fit_prosumer_weights_measured(r, PROSUMER_KEYS), n_boot=500, seed=12)
    t_rec, _, _ = gather_trade_records()
    tb = bootstrap_pipeline(t_rec, trade_pipeline, n_boot=300, seed=3)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    _plot(ax[0], cb, ["wc1", "wc2"], f"Consumer (n={cb['n_records']})")
    _plot(ax[1], pb, ["wp1", "wp2"], f"Prosumer (n={pb['n_records']})")
    _plot(ax[2], tb, ["w_accuracy", "w_timeliness", "w_cancellation", "w_dispute"], f"Trade-reliability (n={tb['n_records']})")
    save(fig, "measured_weight_bootstrap.png")

    net = {}
    for frac in (0.3, 0.5):
        for step in (0.5, 1.0, 2.0):
            try:
                rec, _ = split_and_estimate(profiles, frac, step)
            except ValueError as e:
                net[f"calib_{frac}_step_{step}"] = {"error": str(e)}
                continue
            net[f"calib_{frac}_step_{step}"] = {
                k: levels(rec, s, CONSUMER_KEYS, "home_id") for k, s in score_variants(rec, fit_drop_ref(rec)).items()}

    flat = lambda d: [x for v in d.values() for x in v]
    out = {
        "script_path": "experiments/paper_figures_experiment.py",
        "learned_weights_independent_targets": {"wc1": wc, "wp1": wp},
        "bounded_learned_range": {"consumer": [min(flat(ch)), max(flat(ch))], "prosumer": [min(flat(ph)), max(flat(ph))]},
        "bootstrap_90ci": {"wc1": [cb["wc1"]["ci_5"], cb["wc1"]["ci_95"]], "wp1": [pb["wp1"]["ci_5"], pb["wp1"]["ci_95"]]},
        "rank_levels_all_days": {
            "consumer": {f"wc1={w}": levels(c_rec, consumer_scores(c_rec, w, B), CONSUMER_KEYS, "home_id") for w in (0.0, 0.5, wc)},
            "prosumer": {f"wp1={w}": levels(p_rec, prosumer_scores(p_rec, w), PROSUMER_KEYS, "bus") for w in (0.5, wp)},
        },
        "rank_levels_network_position": net,
    }
    with open(os.path.join(RESULTS_DIR, "rank_levels.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))
