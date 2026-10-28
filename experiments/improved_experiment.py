"""
Improved model: weight learning + bounded terms, validated on the same real
data as the base-model experiments, for a direct before/after comparison.

Run from the project root: python experiments/improved_experiment.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_all_consumer_profiles, load_prosumer_network, build_house_complex_profiles
from src.reputation_v2 import (
    ConsumerParamsV2, ProsumerParamsV2,
    consumer_reputation_update_v2, prosumer_reputation_update_v2,
    consumer_price_v2, prosumer_price_v2,
)
from src.weight_optimizer import optimize_consumer_weights, optimize_prosumer_weights

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

BENCHMARK_KWH = 5.0
HOUSE_BUSES = [3, 7, 8, 10, 11]


def gather_consumer_records():
    profiles = load_all_consumer_profiles()
    records = []
    for home_id, prof in profiles.items():
        for _, row in prof.daily.iterrows():
            records.append({"home_id": home_id, "peak_current_A": row["peak_current_A"],
                             "daily_energy_kWh": row["daily_energy_kWh"],
                             "voltage_sag_V": row["voltage_sag_V"]})
    return records, profiles


def gather_prosumer_daily():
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


def gather_prosumer_records(daily):
    records = []
    for d, group in daily.groupby("date"):
        mk_values = {row.bus: row.EE * row.bus for row in group.itertuples()}
        mk_avg = sum(mk_values.values()) / len(mk_values)
        for row in group.itertuples():
            records.append({"bus": row.bus, "date": d, "m_k": mk_values[row.bus],
                             "m_k_avg": mk_avg, "EE": row.EE, "EI": row.EI})
    return records


def run_weight_learning():
    c_records, _ = gather_consumer_records()
    ips = np.array([r["peak_current_A"] for r in c_records])
    ip_safe = ips.mean() + ips.std()
    c_result = optimize_consumer_weights(c_records, BENCHMARK_KWH, ip_safe)

    daily = gather_prosumer_daily()
    p_records = gather_prosumer_records(daily)
    mks = np.array([r["m_k"] for r in p_records])
    mk_safe = mks.mean() + mks.std()
    p_result = optimize_prosumer_weights(p_records, mk_safe)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(c_result["w_grid"], c_result["losses"])
    axes[0].axvline(0.5, color="gray", linestyle=":", label="base paper (0.5)")
    axes[0].axvline(c_result["wc1"], color="red", linestyle="--", label=f"learned ({c_result['wc1']:.2f})")
    axes[0].set_xlabel("wc1  (wc2 = 1 - wc1)")
    axes[0].set_ylabel("MSE vs. independent stress target")
    axes[0].set_title("Consumer weight optimization")
    axes[0].legend(fontsize=8)

    axes[1].plot(p_result["w_grid"], p_result["losses"])
    axes[1].axvline(0.5, color="gray", linestyle=":", label="base paper (0.5)")
    axes[1].axvline(p_result["wp1"], color="red", linestyle="--", label=f"learned ({p_result['wp1']:.2f})")
    axes[1].set_xlabel("wp1  (wp2 = 1 - wp1)")
    axes[1].set_ylabel("MSE vs. independent stress target")
    axes[1].set_title("Prosumer weight optimization")
    axes[1].legend(fontsize=8)

    fig.suptitle("Learned weights vs. base paper's arbitrary 0.5 / 0.5")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "weight_optimization.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)

    def pct_improve(res):
        return 100 * (1 - res["loss"] / res["baseline_loss"]) if res["baseline_loss"] > 0 else 0.0

    print(f"Consumer: learned wc1={c_result['wc1']:.3f}, wc2={c_result['wc2']:.3f}  "
          f"(MSE {c_result['loss']:.4f} vs. 0.5/0.5 baseline {c_result['baseline_loss']:.4f}, "
          f"{pct_improve(c_result):.1f}% lower error)")
    print(f"Prosumer: learned wp1={p_result['wp1']:.3f}, wp2={p_result['wp2']:.3f}  "
          f"(MSE {p_result['loss']:.4f} vs. 0.5/0.5 baseline {p_result['baseline_loss']:.4f}, "
          f"{pct_improve(p_result):.1f}% lower error)")

    return out, c_result, p_result


def run_real_data_v2(c_params: ConsumerParamsV2, p_params: ProsumerParamsV2):
    profiles = load_all_consumer_profiles()
    reps = {h: 0.5 for h in profiles}
    history = {h: [] for h in profiles}
    for day_idx in range(max(len(p.daily) for p in profiles.values())):
        for home_id, prof in profiles.items():
            if day_idx >= len(prof.daily):
                continue
            row = prof.daily.iloc[day_idx]
            _, r = consumer_reputation_update_v2(
                row["peak_current_A"], row["daily_energy_kWh"], BENCHMARK_KWH, reps[home_id], c_params)
            reps[home_id] = r
            history[home_id].append(r)

    daily = gather_prosumer_daily()
    buses = sorted(daily["bus"].unique())
    dates = sorted(daily["date"].unique())
    p_reps = {b: 0.5 for b in buses}
    p_history = {b: [] for b in buses}
    for d in dates:
        day_rows = daily[daily["date"] == d]
        mk_values = {row.bus: row.EE * row.bus for row in day_rows.itertuples()}
        mk_avg = sum(mk_values.values()) / len(mk_values)
        for row in day_rows.itertuples():
            _, r = prosumer_reputation_update_v2(mk_values[row.bus], mk_avg, row.EE, row.EI, p_reps[row.bus], p_params)
            p_reps[row.bus] = r
            p_history[row.bus].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for home_id, h in history.items():
        axes[0].plot(h, marker="o", markersize=3, label=f"home {home_id} ({profiles[home_id].phase})")
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_xlabel("day")
    axes[0].set_ylabel("reputation $R_c$ (bounded)")
    axes[0].set_title("Consumer: bounded terms + learned weights")
    axes[0].legend(fontsize=7)

    for b, h in p_history.items():
        axes[1].plot(h, marker="o", markersize=4, label=f"bus {b}")
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_xlabel("day")
    axes[1].set_ylabel("reputation $R_p$ (bounded)")
    axes[1].set_title("Prosumer: bounded terms + learned weights")
    axes[1].legend(fontsize=8)

    fig.suptitle("Improved model: real-data validation (no out-of-[0,1] excursions)")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "improved_real_data.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)

    rows = []
    for home_id in profiles:
        final_r = history[home_id][-1] if history[home_id] else 0.5
        price = consumer_price_v2(0.1587, final_r)
        rows.append(("consumer", home_id, round(final_r, 4), round(price, 4)))
    for b in buses:
        final_r = p_history[b][-1] if p_history[b] else 0.5
        price = prosumer_price_v2(0.1587, final_r)
        rows.append(("prosumer", b, round(final_r, 4), round(price, 4)))

    return out, rows


if __name__ == "__main__":
    out_w, c_result, p_result = run_weight_learning()
    print("saved:", out_w)

    c_params = ConsumerParamsV2(wc1=c_result["wc1"], wc2=c_result["wc2"])
    p_params = ProsumerParamsV2(wp1=p_result["wp1"], wp2=p_result["wp2"])
    out_r, rows = run_real_data_v2(c_params, p_params)
    print("saved:", out_r)
    print(f"{'type':>10} {'id':>5} {'final_R':>9} {'price(EUR/kWh)':>15}")
    for r in rows:
        print(f"{r[0]:>10} {r[1]:>5} {r[2]:>9} {r[3]:>15}")
