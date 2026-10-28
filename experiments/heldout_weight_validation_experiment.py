"""
Weight-learning validation: held-out evaluation, and a target that does not
reuse the score's own inputs.

The MSE reductions in results/unified_results_table.md Table 2 have two
weaknesses this script addresses:

  1. They are in-sample -- the safety thresholds, the target's min-max
     scales and the weights are all fit on the same pooled records the MSE
     is then measured on. Here every result is also reported under
     leave-one-group-out cross-validation (src/weight_optimizer.py,
     cross_validate_*), refitting everything data-derived per fold:
         consumer -- leave one household out (8 folds)
         prosumer -- leave one bus out (5 folds)
         trade    -- leave one day out (7 folds); only 2 buses have enough
                     trade volume, so leave-one-bus-out would be 2 folds
                     of 7 records each, too few to fit 4 weights on
  2. The original "stress proxy" targets are reshapings of the same raw
     measurements the scores use. Here each grid-behavior score is also
     fit against a target outside its inputs:
         consumer -- measured daily voltage sag at the household's
                     connection point (data_loader.daily_voltage_sag)
         prosumer -- self-induced voltage rise and sag per household, from
                     AC power flow of the dataset's injections on the CIGRE MV
                     feeder (src/grid_voltage_impact.py)
     The trade-reliability layer has no such outcome in any dataset, so it
     keeps its harm-index proxy, which is a function of its own four
     indicators -- reported here held-out, but still not independent.

Bootstrap CIs (percentile, refitting everything per resample) are reported
for the learned weights under the measured targets, matching
statistical_rigor_experiment.py's method.

Run from the project root: python experiments/heldout_weight_validation_experiment.py
(about 5 minutes, dominated by ~4,000 power flows)
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.bootstrap import bootstrap_pipeline
from src.data_loader import load_prosumer_network, build_house_complex_profiles
from src.grid_voltage_impact import interval_voltage_changes, daily_voltage_impact, HOUSE_BUSES
from src.reputation_v2 import ConsumerParamsV2, ProsumerParamsV2, consumer_indicators, prosumer_indicators
from src.trade_reliability import TradeWeights, window_reliability_score
from src.weight_optimizer import (
    optimize_consumer_weights, optimize_prosumer_weights, optimize_trade_weights,
    fit_consumer_weights_measured, fit_prosumer_weights_measured,
    measured_target, consumer_scores, prosumer_scores,
    cross_validate_consumer_weights, cross_validate_prosumer_weights, cross_validate_trade_weights,
)

from experiments.improved_experiment import gather_consumer_records, gather_prosumer_daily, gather_prosumer_records, BENCHMARK_KWH
from experiments.trade_reliability_experiment import gather_trade_records, _daily_windows

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CONSUMER_KEYS = ("voltage_sag_V",)
PROSUMER_KEYS = ("rise_per_household_pu", "sag_per_household_pu")
N_BOOT = 500


def gather_trade_records_with_groups() -> list[dict]:
    """Same records as gather_trade_records, tagged with bus and day so they can be grouped."""
    _, events_by_bus, _ = gather_trade_records()
    records = []
    for bus, events in events_by_bus.items():
        for day, day_events in _daily_windows(events).items():
            records.append({**window_reliability_score(day_events, TradeWeights()), "bus": bus, "day": day})
    return records


def attach_voltage_impact(p_records: list[dict]) -> tuple[list[dict], pd.DataFrame]:
    profiles = build_house_complex_profiles(load_prosumer_network())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandapower/pandas deprecation noise, not results
        per_interval = interval_voltage_changes(profiles, HOUSE_BUSES)
    units = profiles.groupby("bus")["units"].first().to_dict()
    daily = daily_voltage_impact(per_interval, units)
    lookup = daily.set_index(["bus", "date"])
    out = [{**r, **{k: float(lookup.at[(r["bus"], r["date"]), k]) for k in PROSUMER_KEYS}} for r in p_records]
    return out, daily


def spearman(a, b) -> float:
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def indicator_diagnostics(c_records, p_records) -> dict:
    """How each bounded score indicator relates to the measured stress (Spearman;
    a good indicator should be negatively correlated -- high indicator, low stress)."""
    cp, pp_ = ConsumerParamsV2(), ProsumerParamsV2()
    ci = [consumer_indicators(r["peak_current_A"], r["daily_energy_kWh"], BENCHMARK_KWH, cp) for r in c_records]
    pi = [prosumer_indicators(r["m_k"], r["m_k_avg"], r["EE"], r["EI"], pp_) for r in p_records]
    sag = [r["voltage_sag_V"] for r in c_records]
    return {
        "consumer_vs_voltage_sag": {
            "term_current": spearman([i[0] for i in ci], sag),
            "term_consumption": spearman([i[1] for i in ci], sag),
            "raw_peak_current": spearman([r["peak_current_A"] for r in c_records], sag),
            "raw_daily_energy": spearman([r["daily_energy_kWh"] for r in c_records], sag),
        },
        "prosumer_vs_voltage_rise": {
            "term_momentum": spearman([i[0] for i in pi], [r["rise_per_household_pu"] for r in p_records]),
            "term_export": spearman([i[1] for i in pi], [r["rise_per_household_pu"] for r in p_records]),
        },
        "prosumer_vs_voltage_sag": {
            "term_momentum": spearman([i[0] for i in pi], [r["sag_per_household_pu"] for r in p_records]),
            "term_export": spearman([i[1] for i in pi], [r["sag_per_household_pu"] for r in p_records]),
        },
    }


def rank_agreement(records: list[dict], scores_fn, keys: tuple[str, ...], group_key: str, weights: dict) -> dict:
    """
    Reputation is used to rank and threshold participants, so MSE alone can
    reward a weight that only shifts the score's mean toward the target's.
    For each weight setting: Spearman between score and measured target
    pooled over all records (between participants), and the mean of the
    per-participant Spearman over that participant's own days (within
    participants).
    """
    y, _ = measured_target(records, keys)
    groups = [r[group_key] for r in records]
    out = {}
    for label, w in weights.items():
        df = pd.DataFrame({"s": scores_fn(records, w), "y": y, "g": groups})
        within = [g["s"].corr(g["y"], method="spearman") for _, g in df.groupby("g")]
        out[label] = {"weight": w, "spearman_pooled": float(df["s"].corr(df["y"], method="spearman")),
                      "spearman_within_mean": float(np.nanmean(within)),
                      "spearman_within_min": float(np.nanmin(within)),
                      "spearman_within_max": float(np.nanmax(within))}
    return out


def boot_summary(boot: dict, key: str) -> dict:
    return {"point": boot[key]["point"], "ci_5": boot[key]["ci_5"], "ci_95": boot[key]["ci_95"],
            "win_rate": boot["win_rate"], "n_boot_successful": boot["n_boot_successful"]}


def in_sample(res: dict, wkey: str) -> dict:
    return {wkey: res[wkey], "mse": res["loss"], "baseline_mse": res["baseline_loss"],
            "reduction_pct": 100 * (1 - res["loss"] / res["baseline_loss"]) if res["baseline_loss"] > 0 else 0.0}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):  # numpy scalar
        return x.item()
    if hasattr(x, "isoformat"):  # datetime.date fold labels
        return x.isoformat()
    return x


if __name__ == "__main__":
    print("Loading consumer records...")
    c_records, _ = gather_consumer_records()
    print("Loading prosumer records + running power flow (~5 min)...")
    p_records, voltage_daily = attach_voltage_impact(gather_prosumer_records(gather_prosumer_daily()))
    print("Loading trade records...")
    t_records = gather_trade_records_with_groups()

    ips = np.array([r["peak_current_A"] for r in c_records])
    mks = np.array([r["m_k"] for r in p_records])
    t_fit = optimize_trade_weights(t_records)

    results = {
        "consumer": {
            "proxy": {
                "target": "stress proxy (overcurrent + overconsumption; same inputs as the score)",
                "in_sample": in_sample(optimize_consumer_weights(c_records, BENCHMARK_KWH, ips.mean() + ips.std()), "wc1"),
                "heldout": {"grouping": "leave-one-household-out",
                            **cross_validate_consumer_weights(c_records, BENCHMARK_KWH)},
            },
            "measured": {
                "target": "measured daily voltage sag at the connection point (not a score input)",
                "in_sample": in_sample(fit_consumer_weights_measured(c_records, BENCHMARK_KWH, CONSUMER_KEYS), "wc1"),
                "heldout": {"grouping": "leave-one-household-out",
                            **cross_validate_consumer_weights(c_records, BENCHMARK_KWH, target_keys=CONSUMER_KEYS)},
                "bootstrap": boot_summary(bootstrap_pipeline(
                    c_records, lambda rs: fit_consumer_weights_measured(rs, BENCHMARK_KWH, CONSUMER_KEYS),
                    n_boot=N_BOOT, seed=11), "wc1"),
            },
        },
        "prosumer": {
            "proxy": {
                "target": "stress proxy (over-momentum + import deficit; same inputs as the score)",
                "in_sample": in_sample(optimize_prosumer_weights(p_records, mks.mean() + mks.std()), "wp1"),
                "heldout": {"grouping": "leave-one-bus-out", **cross_validate_prosumer_weights(p_records)},
            },
            "measured": {
                "target": "power-flow self-induced voltage rise + sag per household, CIGRE MV feeder (not a score input)",
                "in_sample": in_sample(fit_prosumer_weights_measured(p_records, PROSUMER_KEYS), "wp1"),
                "heldout": {"grouping": "leave-one-bus-out",
                            **cross_validate_prosumer_weights(p_records, target_keys=PROSUMER_KEYS)},
                "heldout_by_day": {"grouping": "leave-one-day-out",
                                   **cross_validate_prosumer_weights(p_records, group_key="date",
                                                                     target_keys=PROSUMER_KEYS)},
                "bootstrap": boot_summary(bootstrap_pipeline(
                    p_records, lambda rs: fit_prosumer_weights_measured(rs, PROSUMER_KEYS),
                    n_boot=N_BOOT, seed=12), "wp1"),
            },
        },
        "trade": {
            "proxy": {
                "target": "buyer-harm index (a function of the score's own four indicators; no independent outcome exists)",
                "in_sample": in_sample({**t_fit, "w": [t_fit["w_accuracy"], t_fit["w_timeliness"],
                                                       t_fit["w_cancellation"], t_fit["w_dispute"]]}, "w"),
                "heldout": {"grouping": "leave-one-day-out", **cross_validate_trade_weights(t_records)},
            },
        },
    }
    diagnostics = indicator_diagnostics(c_records, p_records)
    c_w = results["consumer"]["measured"]["in_sample"]["wc1"]
    p_w = results["prosumer"]["measured"]["in_sample"]["wp1"]
    rank = {
        "consumer": rank_agreement(c_records, lambda rs, w: consumer_scores(rs, w, BENCHMARK_KWH), CONSUMER_KEYS,
                                   "home_id", {"consumption_only_wc1_0": 0.0, "baseline_0.5": 0.5, "learned": c_w}),
        "prosumer": rank_agreement(p_records, prosumer_scores, PROSUMER_KEYS, "bus",
                                   {"export_only_wp1_0": 0.0, "baseline_0.5": 0.5, "learned": p_w}),
    }

    print(f"\n{'Domain/target':<20} {'in-sample w':>12} {'in-sample red.':>15} {'held-out red.':>14} {'folds won':>10} "
          f"{'w across folds':>16}")
    for dom, targets in results.items():
        for tname, r in targets.items():
            ins, ho = r["in_sample"], r["heldout"]
            w = ins.get("wc1", ins.get("wp1"))
            wr = ho["weight_range_across_folds"]
            print(f"{dom + '/' + tname:<20} {(f'{w:.2f}' if w is not None else '4 weights'):>12} "
                  f"{ins['reduction_pct']:>14.1f}% {ho['heldout_reduction_pct']:>13.1f}% "
                  f"{ho['folds_learned_better']:>5}/{ho['n_folds']:<4} "
                  f"{(f'[{wr[0]:.2f}, {wr[1]:.2f}]' if wr else '-'):>16}")
    for dom in ("consumer", "prosumer"):
        b = results[dom]["measured"]["bootstrap"]
        print(f"{dom} measured-target bootstrap: w={b['point']:.2f}, 90% CI [{b['ci_5']:.2f}, {b['ci_95']:.2f}], "
              f"win rate {b['win_rate']:.1%}")
    hbd = results["prosumer"]["measured"]["heldout_by_day"]
    print(f"prosumer measured, leave-one-day-out: {hbd['heldout_reduction_pct']:.1f}% "
          f"({hbd['folds_learned_better']}/{hbd['n_folds']} folds)")
    print("indicator diagnostics (Spearman):", json.dumps(diagnostics, indent=1))
    for dom, rows in rank.items():
        for label, r in rows.items():
            print(f"rank agreement {dom}/{label} (w={r['weight']:.2f}): pooled {r['spearman_pooled']:+.3f}, "
                  f"within mean {r['spearman_within_mean']:+.3f} [{r['spearman_within_min']:+.2f}, "
                  f"{r['spearman_within_max']:+.2f}]")

    out = {
        "experiment": {
            "script_path": "experiments/heldout_weight_validation_experiment.py",
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "protocol": ("Leave-one-group-out cross-validation. Per fold, safety thresholds, target min-max scales and "
                     "weights are fit on the training groups only; the held-out group is scored with them "
                     "(held-out target values outside the training min-max range are clipped to [0,1]). "
                     "Out-of-fold squared errors are pooled over all records. Baseline is 0.5/0.5 "
                     "(consumer, prosumer) or 0.25 each (trade), scored against the same held-out targets."),
        "limitations": [
            "Consumer voltage sag also reflects upstream network conditions the household does not control; "
            "within-home 5-minute voltage/current correlation is -0.16 to -0.45.",
            "Prosumer voltage impact is computed, not measured: the 5 house buses of the simulated 13-bus dataset are mapped onto the CIGRE MV "
            "benchmark buses with the same index (the dataset has no line impedances), with CIGRE's published loads "
            "as background, and per-household impact is the cluster impact divided by house count (linearization).",
            "In the 13-bus dataset the PV series is identical at every bus and house loads repeat on weekdays, so "
            "prosumer variation across days comes from one shared PV curve and across buses from load scale and "
            "network position only.",
            "The trade-reliability target remains a function of the score's own indicators; held-out evaluation "
            "addresses in-sample fitting only.",
            "Fold counts are small (8, 5, 7), so per-fold win counts are descriptive, not a significance test.",
        ],
        "results": results,
        "indicator_diagnostics_spearman": diagnostics,
        "rank_agreement_with_measured_target": rank,
        "prosumer_voltage_impact_daily": voltage_daily.to_dict(orient="records"),
    }
    out_path = os.path.join(RESULTS_DIR, "heldout_weight_validation.json")
    with open(out_path, "w") as f:
        json.dump(_jsonable(out), f, indent=2)
    print("\nsaved:", out_path)
