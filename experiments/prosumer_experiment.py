"""
Prosumer-side reputation experiments.

Data scope: the 13-bus network dataset bundles both residential "house
complexes" (clusters of ~60-115 individual houses sharing a bus, scaled down
to a representative single household via src.data_loader's per-unit
normalization) and large commercial buildings (shopping mall / hospital /
office buildings, each a single large consumer with comparatively tiny
rooftop PV). Mixing those two scales together in one population distorts the
reputation comparison (a mall will always look like a terrible "prosumer"
simply because of its size, not its behaviour). We therefore restrict this
experiment to the five house-complex buses {3, 7, 8, 10, 11}, which is the
residential P2P market the paper is actually describing.

1) Synthetic cohort simulation, analogous to the paper's Fig. 3:
     (a) vary momentum M_k via the distance proxy d, net-export ratio fixed
     (b) vary the net-export ratio via E_E, with d solved per-archetype so
         M_k stays constant (matching "momentum assumed constant" in the
         paper's description of this sub-figure)

2) Real-data validation: the five real house-complex buses, run day-by-day
   over the dataset's 7 real days (the base paper only had 1 real day and
   had to GAN-augment to get 100 synthetic instances; we have 7 genuine days).

Run from the project root: python -m experiments (or directly as a script).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_prosumer_network, build_house_complex_profiles
from src.reputation import ProsumerParams, prosumer_reputation_update, normalize_reputation, prosumer_price

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

RNG = np.random.default_rng(7)
N_ITER = 100
HOUSE_BUSES = [3, 7, 8, 10, 11]

# Real-data-derived stats (house-complex buses only, per representative unit)
POP_EE_MEAN, POP_EE_STD = 0.24, 0.55   # kWh/day exported
POP_EI_MEAN, POP_EI_STD = 21.7, 24.2   # kWh/day imported
POP_D_MIN, POP_D_MAX = 2, 13           # bus-distance proxy range
N_BACKGROUND = 25


def _daily_bus_energy() -> pd.DataFrame:
    net = load_prosumer_network()
    prof = build_house_complex_profiles(net)
    prof = prof[prof["bus"].isin(HOUSE_BUSES)].copy()
    prof["date"] = prof["timestamp"].dt.date
    prof["export_kWh"] = prof["net_export_MW_per_unit"].clip(lower=0) * 0.25 * 1000
    prof["import_kWh"] = (-prof["net_export_MW_per_unit"].clip(upper=0)) * 0.25 * 1000
    daily = prof.groupby(["bus", "date"], as_index=False).agg(EE=("export_kWh", "sum"), EI=("import_kWh", "sum"))
    daily["EE"] = daily["EE"].clip(lower=0.01)
    daily["EI"] = daily["EI"].clip(lower=0.5)
    return daily


def _sample_background(reps: list[float], params: ProsumerParams) -> list[float]:
    raw = []
    for i in range(N_BACKGROUND):
        ee = max(RNG.normal(POP_EE_MEAN, POP_EE_STD), 0.01)
        ei = max(RNG.normal(POP_EI_MEAN, POP_EI_STD), 0.5)
        d = RNG.uniform(POP_D_MIN, POP_D_MAX)
        mk = ee * d
        mk_avg = POP_EE_MEAN * (POP_D_MIN + POP_D_MAX) / 2  # fixed reference average momentum
        _, r = prosumer_reputation_update(mk, mk_avg, ee, ei, reps[i], params)
        raw.append(r)
    return raw


def run_synthetic_cohorts(params: ProsumerParams):
    mk_avg_ref = POP_EE_MEAN * (POP_D_MIN + POP_D_MAX) / 2
    ee_fixed, ei_fixed = POP_EE_MEAN, POP_EI_MEAN

    # (a) vary distance d -> varies M_k, export ratio fixed
    d_levels = {"low (<40%)": 0.3 * POP_D_MAX, "medium (40-80%)": 0.6 * POP_D_MAX, "high (>80%)": 0.9 * POP_D_MAX}
    hist_mk = {n: [] for n in d_levels}
    reps = {n: 0.5 for n in d_levels}
    bg_reps = [0.5] * N_BACKGROUND
    for _ in range(N_ITER):
        raw_r = {}
        for n, d in d_levels.items():
            ee = max(ee_fixed * (1 + RNG.normal(0, 0.05)), 0.01)
            mk = ee * d
            _, r = prosumer_reputation_update(mk, mk_avg_ref, ee, ei_fixed, reps[n], params)
            raw_r[n] = r
        bg_raw = _sample_background(bg_reps, params)
        max_r = max(list(raw_r.values()) + bg_raw)
        for n in d_levels:
            reps[n] = normalize_reputation(raw_r[n], max_r) if max_r != 0 else 0.5
            hist_mk[n].append(reps[n])
        bg_reps = [normalize_reputation(r, max_r) if max_r != 0 else 0.5 for r in bg_raw]

    # (b) vary E_E (export ratio) with M_k held constant via d = Mk_ref/EE
    ee_levels = {"low (<40%)": 0.3 * (POP_EE_MEAN + POP_EE_STD), "medium (40-80%)": 0.6 * (POP_EE_MEAN + POP_EE_STD),
                 "high (>80%)": 0.9 * (POP_EE_MEAN + POP_EE_STD)}
    mk_const = ee_fixed * (POP_D_MIN + POP_D_MAX) / 2
    hist_ee = {n: [] for n in ee_levels}
    reps2 = {n: 0.5 for n in ee_levels}
    bg_reps2 = [0.5] * N_BACKGROUND
    for _ in range(N_ITER):
        raw_r = {}
        for n, ee0 in ee_levels.items():
            ee = max(ee0 * (1 + RNG.normal(0, 0.05)), 0.01)
            mk = mk_const  # held constant by construction (d solved implicitly)
            _, r = prosumer_reputation_update(mk, mk_avg_ref, ee, ei_fixed, reps2[n], params)
            raw_r[n] = r
        bg_raw = _sample_background(bg_reps2, params)
        max_r = max(list(raw_r.values()) + bg_raw)
        for n in ee_levels:
            reps2[n] = normalize_reputation(raw_r[n], max_r) if max_r != 0 else 0.5
            hist_ee[n].append(reps2[n])
        bg_reps2 = [normalize_reputation(r, max_r) if max_r != 0 else 0.5 for r in bg_raw]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, h in hist_mk.items():
        axes[0].plot(h, label=n)
    axes[0].set_title("(a) Reputation vs. average momentum")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("normalized reputation $R_p$")
    axes[0].legend(fontsize=8)
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1)

    for n, h in hist_ee.items():
        axes[1].plot(h, label=n)
    axes[1].set_title("(b) Reputation vs. net exports")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("normalized reputation $R_p$")
    axes[1].legend(fontsize=8)
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1)

    fig.suptitle("Synthetic cohort simulation (Fig. 3 analogue, base-paper algorithm)")
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "prosumer_fig3_synthetic.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_real_data_validation(params: ProsumerParams):
    daily = _daily_bus_energy()
    buses = sorted(daily["bus"].unique())
    dates = sorted(daily["date"].unique())

    reps = {b: 0.5 for b in buses}
    history = {b: [] for b in buses}
    bg_reps = [0.5] * N_BACKGROUND

    for d in dates:
        day_rows = daily[daily["date"] == d]
        mk_values = {row.bus: row.EE * row.bus for row in day_rows.itertuples()}
        mk_avg = sum(mk_values.values()) / len(mk_values)

        raw_r = {}
        for row in day_rows.itertuples():
            mk = mk_values[row.bus]
            _, r = prosumer_reputation_update(mk, mk_avg, row.EE, row.EI, reps[row.bus], params)
            raw_r[row.bus] = r

        bg_raw = _sample_background(bg_reps, params)
        max_r = max(list(raw_r.values()) + bg_raw)
        for b, r in raw_r.items():
            reps[b] = normalize_reputation(r, max_r) if max_r != 0 else 0.5
            history[b].append(reps[b])
        bg_reps = [normalize_reputation(r, max_r) if max_r != 0 else 0.5 for r in bg_raw]

    fig, ax = plt.subplots(figsize=(8, 5))
    for b, h in history.items():
        ax.plot(h, marker="o", markersize=4, label=f"bus {b}")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("day (chronological transaction session)")
    ax.set_ylabel("normalized reputation $R_p$")
    ax.set_title("Real-data validation: 5 house-complex buses, 13-bus network, 7 real days")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "prosumer_real_data.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    rows = []
    for b in buses:
        final_r = history[b][-1] if history[b] else 0.5
        price = prosumer_price(energy_price=0.1587, reputation_normalized=final_r, params=params)
        rows.append((b, len(history[b]), round(final_r, 4), round(price, 4)))
    return out_path, rows, history


if __name__ == "__main__":
    params = ProsumerParams()
    p1 = run_synthetic_cohorts(params)
    print("saved:", p1)
    p2, rows, _ = run_real_data_validation(params)
    print("saved:", p2)
    print(f"{'bus':>5} {'days':>5} {'final_Rp':>9} {'sell_price(EUR/kWh)':>20}")
    for r in rows:
        print(f"{r[0]:>5} {r[1]:>5} {r[2]:>9} {r[3]:>20}")
