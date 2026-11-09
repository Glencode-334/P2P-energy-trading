"""
Does a meter-estimated network-position term fix the between-household
mis-ranking found in heldout_weight_validation_experiment.py?

Protocol
  * Each household's days (full days only, as in data_loader) are split in
    time: the first half is the CALIBRATION period, the second half the
    EVALUATION period. The household's network impedance Z
    (src/network_position.py) is estimated from calibration-period data only;
    every score below is evaluated on evaluation-period days only, so Z is
    never estimated from a day it is scored on.
  * Target: measured daily voltage sag (as in Section VI-B of the paper).
  * Scores compared on the identical evaluation records:
        equal       reputation_v2, wc1 = 0.5
        current     reputation_v2, wc1 = 1 (the learned weight of VI-B)
        consumption reputation_v2, wc1 = 0
        drop        own voltage drop Z x I_peak only (w_drop = 1)
        drop+cons   w_drop = 0.5
        location    Z alone -- a diagnostic, not a proposed score: how much
                    of the ranking is where the household is, regardless of
                    what it does
  * Metrics: Spearman between score and target pooled over records (between
    households) and averaged within households; a household-cluster
    bootstrap (households resampled with replacement) for 90% CIs, since
    records from one household are not independent; leave-one-household-out
    MSE for the learned weights.
  * Robustness: the step threshold and the calibration split are varied.

Run from the project root: python experiments/network_position_experiment.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_all_consumer_profiles
from src.network_position import estimate_network_impedance
from src.weight_optimizer import (
    consumer_scores, network_scores, fit_drop_ref, measured_target,
    cross_validate_consumer_weights, cross_validate_network_weights,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
BENCHMARK_KWH = 5.0
KEYS = ("voltage_sag_V",)
MIN_STEP_A = 1.0
N_BOOT = 2000


def split_and_estimate(profiles, calib_fraction: float = 0.5, min_step_A: float = MIN_STEP_A):
    """Returns (evaluation records with z_ohm, per-home impedance info).
    Calibration = every logged interval before the first evaluation day."""
    records, info = [], {}
    for h, prof in profiles.items():
        days = sorted(prof.daily.index)
        n_cal = int(np.floor(len(days) * calib_fraction))
        eval_days = days[n_cal:]
        first_eval = pd.Timestamp(eval_days[0])
        cal_vi = prof.phase_vi[prof.phase_vi["timestamp"] < first_eval]
        est = estimate_network_impedance(cal_vi, min_step_A=min_step_A)
        eval_vi = prof.phase_vi[prof.phase_vi["timestamp"] >= first_eval]
        try:
            z_eval_only = estimate_network_impedance(eval_vi, min_step_A=min_step_A)["z_ohm"]
        except ValueError:
            z_eval_only = float("nan")
        info[h] = {"z_ohm": est["z_ohm"], "n_steps": est["n_steps"], "n_calibration_days": n_cal,
                   "n_evaluation_days": len(eval_days), "phase": prof.phase,
                   "z_ohm_from_evaluation_period_diagnostic_only": z_eval_only}
        for d in eval_days:
            row = prof.daily.loc[d]
            records.append({"home_id": h, "date": d, "peak_current_A": float(row["peak_current_A"]),
                            "daily_energy_kWh": float(row["daily_energy_kWh"]),
                            "voltage_sag_V": float(row["voltage_sag_V"]), "z_ohm": est["z_ohm"]})
    return records, info


def score_variants(records, drop_ref):
    return {
        "equal_v2": consumer_scores(records, 0.5, BENCHMARK_KWH),
        "current_only_v2": consumer_scores(records, 1.0, BENCHMARK_KWH),
        "consumption_only_v2": consumer_scores(records, 0.0, BENCHMARK_KWH),
        "drop_only": network_scores(records, 1.0, BENCHMARK_KWH, drop_ref),
        "drop_plus_consumption": network_scores(records, 0.5, BENCHMARK_KWH, drop_ref),
        "location_only_diagnostic": -np.array([r["z_ohm"] for r in records]),
    }


def spearman(a, b) -> float:
    """NaN when either input is constant (correlation undefined) -- e.g. the
    location-only score within one household."""
    a, b = pd.Series(a), pd.Series(b)
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(a.corr(b, method="spearman"))


def rank_metrics(records, scores: dict) -> dict:
    y, _ = measured_target(records, KEYS)
    homes = np.array([r["home_id"] for r in records])
    out = {}
    for name, s in scores.items():
        within = [spearman(s[homes == h], y[homes == h]) for h in np.unique(homes)]
        within = [w for w in within if not np.isnan(w)]
        out[name] = {"spearman_pooled": spearman(s, y),
                     "spearman_within_mean": float(np.mean(within)) if within else None}
    return out


def cluster_bootstrap(records, drop_ref, n_boot: int = N_BOOT, seed: int = 21) -> dict:
    """Resample households with replacement; recompute the pooled Spearman of
    each variant (and of drop_only minus current_only) on the resampled set.
    The target scaling is refit per resample; drop_ref is held fixed (it only
    shifts a monotone term and cannot change a single-term ranking)."""
    rng = np.random.default_rng(seed)
    homes = sorted({r["home_id"] for r in records})
    by_home = {h: [r for r in records if r["home_id"] == h] for h in homes}
    samples: dict[str, list] = {}
    for _ in range(n_boot):
        pick = rng.choice(homes, size=len(homes), replace=True)
        rs = [r for h in pick for r in by_home[h]]
        y, _ = measured_target(rs, KEYS)
        for name, s in score_variants(rs, drop_ref).items():
            samples.setdefault(name, []).append(spearman(s, y))
    diff = np.array(samples["drop_only"]) - np.array(samples["current_only_v2"])
    out = {name: {"ci_5": float(np.nanpercentile(v, 5)), "ci_95": float(np.nanpercentile(v, 95))}
           for name, v in samples.items()}
    out["drop_only_minus_current_only"] = {"ci_5": float(np.nanpercentile(diff, 5)),
                                           "ci_95": float(np.nanpercentile(diff, 95)),
                                           "fraction_positive": float(np.mean(diff > 0))}
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return x


if __name__ == "__main__":
    print("Loading consumer profiles...")
    profiles = load_all_consumer_profiles()

    records, z_info = split_and_estimate(profiles)
    drop_ref = fit_drop_ref(records)
    print(f"\n{len(records)} evaluation household-days; impedance per household (calibration period only):")
    for h, i in z_info.items():
        print(f"  home {h} ({i['phase']}): Z = {i['z_ohm']:.3f} ohm from {i['n_steps']} steps "
              f"[{i['n_calibration_days']} cal / {i['n_evaluation_days']} eval days]; "
              f"evaluation-period Z (diagnostic) = {i['z_ohm_from_evaluation_period_diagnostic_only']:.3f}")
    zc = [i["z_ohm"] for i in z_info.values()]
    ze = [i["z_ohm_from_evaluation_period_diagnostic_only"] for i in z_info.values()]
    stability = spearman(zc, ze)
    print(f"Z stability across periods (Spearman over households): {stability:+.2f}")

    ranks = rank_metrics(records, score_variants(records, drop_ref))
    boot = cluster_bootstrap(records, drop_ref)
    print("\nRank agreement with measured voltage sag (evaluation period):")
    for name, m in ranks.items():
        b = boot[name]
        within = f"{m['spearman_within_mean']:+.3f}" if m["spearman_within_mean"] is not None else "n/a (constant per household)"
        print(f"  {name:<26} pooled {m['spearman_pooled']:+.3f} [90% CI {b['ci_5']:+.2f}, {b['ci_95']:+.2f}]   "
              f"within {within}")
    d = boot["drop_only_minus_current_only"]
    print(f"  drop_only - current_only pooled: 90% CI [{d['ci_5']:+.2f}, {d['ci_95']:+.2f}], "
          f"positive in {d['fraction_positive']:.1%} of resamples")

    cv_v2 = cross_validate_consumer_weights(records, BENCHMARK_KWH, target_keys=KEYS)
    cv_net = cross_validate_network_weights(records, BENCHMARK_KWH, KEYS)
    print("\nLeave-one-household-out MSE (evaluation period):")
    for name, cv, wk in [("v2 learned wc1", cv_v2, "wc1"), ("network learned w_drop", cv_net, "w_drop")]:
        print(f"  {name:<24} equal {cv['heldout_baseline_mse']:.4f} -> learned {cv['heldout_learned_mse']:.4f} "
              f"({cv['heldout_reduction_pct']:+.1f}%, {cv['folds_learned_better']}/{cv['n_folds']} folds), "
              f"weight across folds {cv['weight_range_across_folds']}")

    print("\nRobustness (pooled Spearman, drop_only vs current_only):")
    robustness = []
    for frac in (0.3, 0.5):
        for step in (0.5, 1.0, 2.0):
            try:
                rs, zi = split_and_estimate(profiles, calib_fraction=frac, min_step_A=step)
            except ValueError as e:
                robustness.append({"calib_fraction": frac, "min_step_A": step, "error": str(e)})
                print(f"  calib {frac:.1f}, step {step} A: not estimable ({e})")
                continue
            rk = rank_metrics(rs, score_variants(rs, fit_drop_ref(rs)))
            robustness.append({"calib_fraction": frac, "min_step_A": step, "n_records": len(rs),
                               "drop_only": rk["drop_only"]["spearman_pooled"],
                               "current_only_v2": rk["current_only_v2"]["spearman_pooled"],
                               "location_only_diagnostic": rk["location_only_diagnostic"]["spearman_pooled"]})
            print(f"  calib {frac:.1f}, step {step} A (n={len(rs)}): drop {rk['drop_only']['spearman_pooled']:+.3f}, "
                  f"current {rk['current_only_v2']['spearman_pooled']:+.3f}, "
                  f"location {rk['location_only_diagnostic']['spearman_pooled']:+.3f}")

    out = {
        "experiment": {"script_path": "experiments/network_position_experiment.py",
                       "executed_at_utc": datetime.now(timezone.utc).isoformat()},
        "protocol": ("Per household, days split in time: impedance Z estimated from the first half (calibration), "
                     "all scores evaluated on the second half only. Target: measured daily voltage sag. "
                     "Pooled Spearman CIs from a household-cluster bootstrap (2000 resamples)."),
        "limitations": [
            "8 households: between-household evidence rests on 8 clusters; the cluster bootstrap CIs reflect this.",
            "Z and the target both come from the household's voltage measurements; temporal separation prevents "
            "Z from being estimated on a scored day, but both reflect the same physical connection point.",
            "Z alone ranks households by voltage sag; a term that includes Z partly rewards or penalizes location, "
            "which raises a fairness question for any score used in pricing.",
            "Prosumer side not tested: the 13-bus dataset is simulated and has no voltage measurements.",
        ],
        "min_step_A": MIN_STEP_A, "drop_ref_V": drop_ref, "z_stability_spearman": stability,
        "impedance_by_household": z_info, "rank_agreement": ranks, "cluster_bootstrap_90ci": boot,
        "loho_mse": {"v2_learned_wc1": cv_v2, "network_learned_w_drop": cv_net},
        "robustness": robustness,
    }
    path = os.path.join(RESULTS_DIR, "network_position.json")
    with open(path, "w") as f:
        json.dump(_jsonable(out), f, indent=2)
    print("\nsaved:", path)
