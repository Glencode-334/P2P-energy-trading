"""
Consumer-side reputation experiments.

1) Synthetic cohort simulation, replicating the shape of the paper's Fig. 2:
   three archetypal consumers (low/medium/high) run for N iterations, with
   their raw score normalized each iteration against the best performer in
   that cohort (as described in Section III-E-1: "dividing the individual
   score from the maximum score for the considered transaction session").

2) Real-data validation: the actual 8 GECAD households, run day-by-day in
   chronological order as successive "transaction sessions", which the base
   paper itself could not do for the prosumer side (it fell back to GAN
   augmentation) - here we have enough real days to skip that step.

Run from the project root: python -m experiments.consumer_experiment
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_all_consumer_profiles
from src.reputation import ConsumerParams, consumer_reputation_update, normalize_reputation, consumer_price

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

RNG = np.random.default_rng(42)
N_ITER = 100
BENCHMARK_KWH = 5.0  # Ed, as stated in the paper (Portuguese single-family average)

# Real-data-derived population stats (8 GECAD households), used to populate a
# realistic market background. The paper normalizes "by dividing the
# individual score from the maximum score for the considered transaction
# session" but does not say how many participants are in that session,
# Comparing only the 3 named archetypes against each other makes whichever
# one scores highest peg permanently at 1.0 (winner-take-all) -- not
# representative of a real multi-participant market. We instead normalize
# each named archetype against a simulated background population of
# N_BACKGROUND consumers drawn from the real per-home peak-current and
# daily-energy statistics, which keeps the max achievable score realistic.
POP_IP_MEAN, POP_IP_STD = 8.3, 4.1
POP_ED_MEAN, POP_ED_STD = 5.6, 2.15
N_BACKGROUND = 25


def _simulate_cohorts(cohort_peak_currents: dict[str, float], cohort_energies: dict[str, float],
                       params: ConsumerParams, noise_frac: float = 0.05):
    """Run N_ITER sessions for each named cohort plus a background population,
    normalizing each session's reputation against the session-wide max."""
    names = list(cohort_peak_currents)
    reputations = {n: 0.5 for n in names}
    bg_reputations = [0.5] * N_BACKGROUND
    history = {n: [] for n in names}

    for _ in range(N_ITER):
        raw_r = {}
        for n in names:
            ip = max(cohort_peak_currents[n] * (1 + RNG.normal(0, noise_frac)), 0.1)
            ed = max(cohort_energies[n] * (1 + RNG.normal(0, noise_frac)), 0.1)
            _, r = consumer_reputation_update(ip, ed, BENCHMARK_KWH, reputations[n], params)
            raw_r[n] = r

        bg_raw = []
        for i in range(N_BACKGROUND):
            ip = max(RNG.normal(POP_IP_MEAN, POP_IP_STD), 0.5)
            ed = max(RNG.normal(POP_ED_MEAN, POP_ED_STD), 0.5)
            _, r = consumer_reputation_update(ip, ed, BENCHMARK_KWH, bg_reputations[i], params)
            bg_raw.append(r)

        max_r = max(list(raw_r.values()) + bg_raw)
        for n in names:
            reputations[n] = normalize_reputation(raw_r[n], max_r) if max_r != 0 else 0.5
            history[n].append(reputations[n])
        bg_reputations = [normalize_reputation(r, max_r) if max_r != 0 else 0.5 for r in bg_raw]
    return history


def run_synthetic_cohorts(params: ConsumerParams):
    # Fig 2a analogue: vary peak current (<40%, 40-80%, >80% of a reference max),
    # daily consumption fixed at the benchmark.
    i_ref_max = 20.0  # amps; reference "100%" peak current for the bucket definitions
    hist_current = _simulate_cohorts(
        cohort_peak_currents={"low (<40%)": 0.3 * i_ref_max, "medium (40-80%)": 0.6 * i_ref_max, "high (>80%)": 0.9 * i_ref_max},
        cohort_energies={"low (<40%)": BENCHMARK_KWH, "medium (40-80%)": BENCHMARK_KWH, "high (>80%)": BENCHMARK_KWH},
        params=params,
    )

    # Fig 2b analogue: vary daily consumption (<30% below avg, = avg, >30% above avg),
    # peak current fixed at the average.
    i_avg = 0.6 * i_ref_max
    hist_energy = _simulate_cohorts(
        cohort_peak_currents={"low (<30% of avg)": i_avg, "medium (=avg)": i_avg, "high (>30% of avg)": i_avg},
        cohort_energies={"low (<30% of avg)": 0.7 * BENCHMARK_KWH, "medium (=avg)": BENCHMARK_KWH, "high (>30% of avg)": 1.3 * BENCHMARK_KWH},
        params=params,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, h in hist_current.items():
        axes[0].plot(h, label=n)
    axes[0].set_title("(a) Reputation vs. average peak current")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("normalized reputation $R_c$")
    axes[0].legend(fontsize=8)
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1)

    for n, h in hist_energy.items():
        axes[1].plot(h, label=n)
    axes[1].set_title("(b) Reputation vs. daily consumption")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("normalized reputation $R_c$")
    axes[1].legend(fontsize=8)
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1)

    fig.suptitle("Synthetic cohort simulation (Fig. 2 analogue, base-paper algorithm)")
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "consumer_fig2_synthetic.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_real_data_validation(params: ConsumerParams):
    profiles = load_all_consumer_profiles()

    reputations = {home_id: 0.5 for home_id in profiles}
    history = {home_id: [] for home_id in profiles}
    bg_reputations = [0.5] * N_BACKGROUND
    max_days = max(len(p.daily) for p in profiles.values())

    for day_idx in range(max_days):
        raw_r = {}
        for home_id, prof in profiles.items():
            if day_idx >= len(prof.daily):
                continue
            row = prof.daily.iloc[day_idx]
            _, r = consumer_reputation_update(
                row["peak_current_A"], row["daily_energy_kWh"], BENCHMARK_KWH,
                reputations[home_id], params,
            )
            raw_r[home_id] = r
        if not raw_r:
            continue

        # Only 8 real households is a small normalization pool (same
        # winner-take-all issue as the synthetic cohorts) -- widen it with
        # the same simulated background population used above.
        bg_raw = []
        for i in range(N_BACKGROUND):
            ip = max(RNG.normal(POP_IP_MEAN, POP_IP_STD), 0.5)
            ed = max(RNG.normal(POP_ED_MEAN, POP_ED_STD), 0.5)
            _, r = consumer_reputation_update(ip, ed, BENCHMARK_KWH, bg_reputations[i], params)
            bg_raw.append(r)

        max_r = max(list(raw_r.values()) + bg_raw)
        for home_id, r in raw_r.items():
            reputations[home_id] = normalize_reputation(r, max_r) if max_r != 0 else 0.5
            history[home_id].append(reputations[home_id])
        bg_reputations = [normalize_reputation(r, max_r) if max_r != 0 else 0.5 for r in bg_raw]

    fig, ax = plt.subplots(figsize=(8, 5))
    for home_id, h in history.items():
        ax.plot(h, marker="o", markersize=3, label=f"home {home_id} ({profiles[home_id].phase})")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("day (chronological transaction session)")
    ax.set_ylabel("normalized reputation $R_c$")
    ax.set_title("Real-data validation: 8 GECAD households, day-by-day")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "consumer_real_data.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # final day pricing table
    rows = []
    for home_id, prof in profiles.items():
        final_r = history[home_id][-1] if history[home_id] else 0.5
        price = consumer_price(energy_price=0.1587, reputation_normalized=final_r, params=params)
        rows.append((home_id, prof.phase, len(prof.daily), round(final_r, 4), round(price, 4)))
    return out_path, rows, history


if __name__ == "__main__":
    params = ConsumerParams()
    p1 = run_synthetic_cohorts(params)
    print("saved:", p1)
    p2, rows, _ = run_real_data_validation(params)
    print("saved:", p2)
    print(f"{'home':>5} {'phase':>13} {'days':>5} {'final_Rc':>9} {'price(EUR/kWh)':>15}")
    for r in rows:
        print(f"{r[0]:>5} {r[1]:>13} {r[2]:>5} {r[3]:>9} {r[4]:>15}")
