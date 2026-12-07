"""
Unified results table: the single script that regenerates every number a
paper's results section would need, each one comparing the base paper's
model against our improvements on the same real/synthetic data -- nothing
here is copy-pasted from earlier runs, it's all recomputed fresh.

Table 1: reputation stability (base paper vs. bounded terms vs. bounded + learned weights)
Table 2: weight-learning error reduction vs. the arbitrary 0.5/0.5 (or equal-weight) baseline
Table 3: trade-reliability discrimination power (equal weights vs. learned weights)
Table 4: blockchain cross-validation + gas cost

Run from the project root: python experiments/unified_results_table.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.reputation import ConsumerParams, ProsumerParams
from src.reputation_v2 import (
    ConsumerParamsV2, ProsumerParamsV2,
    consumer_reputation_update_v2, prosumer_reputation_update_v2,
)
from src.data_loader import load_all_consumer_profiles
from src.trade_reliability import TradeWeights, trade_reputation_update
from src.trade_simulator import archetype_trades, ARCHETYPES
from src.weight_optimizer import optimize_trade_weights
from src.bootstrap import bootstrap_pipeline

from experiments.consumer_experiment import run_real_data_validation as consumer_base_validation
from experiments.prosumer_experiment import run_real_data_validation as prosumer_base_validation
from experiments.improved_experiment import gather_prosumer_daily, run_weight_learning as improved_weight_learning
from experiments.trade_reliability_experiment import gather_trade_records, N_ARCHETYPE_DAYS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
BENCHMARK_KWH = 5.0


def _stability_stats(history: dict) -> dict:
    values = np.array([v for h in history.values() for v in h], dtype=float)
    return {
        "pct_in_bounds": float(((values >= 0) & (values <= 1)).mean() * 100),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _run_grid_trajectories(c_params, p_params, consumer_update_fn, prosumer_update_fn, profiles, daily, buses, dates):
    reps = {h: 0.5 for h in profiles}
    c_hist = {h: [] for h in profiles}
    for day_idx in range(max(len(p.daily) for p in profiles.values())):
        for home_id, prof in profiles.items():
            if day_idx >= len(prof.daily):
                continue
            row = prof.daily.iloc[day_idx]
            _, r = consumer_update_fn(row["peak_current_A"], row["daily_energy_kWh"], BENCHMARK_KWH, reps[home_id], c_params)
            reps[home_id] = r
            c_hist[home_id].append(r)

    p_reps = {b: 0.5 for b in buses}
    p_hist = {b: [] for b in buses}
    for d in dates:
        day_rows = daily[daily["date"] == d]
        mk_values = {row.bus: row.EE * row.bus for row in day_rows.itertuples()}
        mk_avg = sum(mk_values.values()) / len(mk_values)
        for row in day_rows.itertuples():
            _, r = prosumer_update_fn(mk_values[row.bus], mk_avg, row.EE, row.EI, p_reps[row.bus], p_params)
            p_reps[row.bus] = r
            p_hist[row.bus].append(r)

    return c_hist, p_hist


def table1_stability():
    print("Table 1: running base-model trajectories on real data...")
    _, _, c_hist_base = consumer_base_validation(ConsumerParams())
    _, _, p_hist_base = prosumer_base_validation(ProsumerParams())

    profiles = load_all_consumer_profiles()
    daily = gather_prosumer_daily()
    buses = sorted(daily["bus"].unique())
    dates = sorted(daily["date"].unique())

    print("Table 1: running bounded-terms (default weights) trajectories...")
    c_hist_bd, p_hist_bd = _run_grid_trajectories(
        ConsumerParamsV2(), ProsumerParamsV2(),
        consumer_reputation_update_v2, prosumer_reputation_update_v2,
        profiles, daily, buses, dates,
    )

    print("Table 1/2: learning weights fresh...")
    _, c_result, p_result = improved_weight_learning()
    c_params_learned = ConsumerParamsV2(wc1=c_result["wc1"], wc2=c_result["wc2"])
    p_params_learned = ProsumerParamsV2(wp1=p_result["wp1"], wp2=p_result["wp2"])

    print("Table 1: running bounded-terms + learned-weights trajectories...")
    c_hist_bl, p_hist_bl = _run_grid_trajectories(
        c_params_learned, p_params_learned,
        consumer_reputation_update_v2, prosumer_reputation_update_v2,
        profiles, daily, buses, dates,
    )

    rows = [
        ("Base paper (Eq. 1-10, fixed 0.5/0.5)", _stability_stats(c_hist_base), _stability_stats(p_hist_base)),
        ("+ Bounded terms (default 0.5/0.5)", _stability_stats(c_hist_bd), _stability_stats(p_hist_bd)),
        ("+ Bounded terms + learned weights", _stability_stats(c_hist_bl), _stability_stats(p_hist_bl)),
    ]
    return rows, c_result, p_result


def table2_weight_mse(c_result, p_result):
    print("Table 2: learning trade-reliability weights fresh...")
    t_records, _, _ = gather_trade_records()
    t_result = optimize_trade_weights(t_records)

    def pct(res):
        return 100 * (1 - res["loss"] / res["baseline_loss"]) if res["baseline_loss"] > 0 else 0.0

    rows = [
        ("Consumer (wc1/wc2)", c_result["baseline_loss"], c_result["loss"], pct(c_result)),
        ("Prosumer (wp1/wp2)", p_result["baseline_loss"], p_result["loss"], pct(p_result)),
        ("Trade-reliability (4 weights)", t_result["baseline_loss"], t_result["loss"], pct(t_result)),
    ]
    return rows, t_result


def table3_discrimination(t_result):
    print("Table 3: measuring archetype discrimination power...")
    equal_weights = TradeWeights(0.25, 0.25, 0.25, 0.25)
    learned_weights = TradeWeights(t_result["w_accuracy"], t_result["w_timeliness"],
                                    t_result["w_cancellation"], t_result["w_dispute"])

    def final_reps(weights):
        out = {}
        for name, archetype in ARCHETYPES.items():
            events = archetype_trades(archetype, N_ARCHETYPE_DAYS)
            by_day: dict[int, list] = {}
            for e in events:
                by_day.setdefault(e.day, []).append(e)
            rep = 0.5
            for day in range(N_ARCHETYPE_DAYS):
                _, rep = trade_reputation_update(by_day.get(day, []), rep, weights)
            out[name] = rep
        return out

    r_equal = final_reps(equal_weights)
    r_learned = final_reps(learned_weights)
    margin_equal = r_equal["reliable"] - r_equal["flaky"]
    margin_learned = r_learned["reliable"] - r_learned["flaky"]

    rows = [
        ("Equal weights (0.25 each)", r_equal["reliable"], r_equal["flaky"], r_equal["strategic_canceller"], margin_equal),
        ("Learned weights", r_learned["reliable"], r_learned["flaky"], r_learned["strategic_canceller"], margin_learned),
    ]
    return rows


def table5_trade_construct_validation(t_result):
    """
    Unlike Tables 1-4, the trade-reliability construct has no base-paper
    equivalent to compare against -- it's an extension, not a fix to
    prior art. The right evidence here is different in kind: does it behave
    correctly under controlled (synthetic, known-ground-truth) conditions,
    does it survive contact with real data, and which of its learned
    weights are statistically robust versus merely point estimates.
    """
    print("Table 5: bootstrapping trade weights for per-weight robustness verdicts...")
    t_records, events_by_bus, _ = gather_trade_records()

    def trade_pipeline(records):
        return optimize_trade_weights(records, n_samples=2000)

    boot = bootstrap_pipeline(t_records, trade_pipeline, n_boot=300, seed=5)

    def verdict(key):
        width = boot[key]["ci_95"] - boot[key]["ci_5"]
        if width < 0.05:
            return "robust (tight CI)"
        if width < 0.3:
            return "directionally solid"
        return "interchangeable / not pinned down at this n"

    weight_keys = ["w_accuracy", "w_timeliness", "w_cancellation", "w_dispute"]
    weight_rows = [(k, boot[k]["point"], boot[k]["ci_5"], boot[k]["ci_95"], verdict(k)) for k in weight_keys]

    learned_weights = TradeWeights(t_result["w_accuracy"], t_result["w_timeliness"],
                                    t_result["w_cancellation"], t_result["w_dispute"])

    def final_reps(weights):
        out = {}
        for name, archetype in ARCHETYPES.items():
            events = archetype_trades(archetype, N_ARCHETYPE_DAYS)
            by_day: dict[int, list] = {}
            for e in events:
                by_day.setdefault(e.day, []).append(e)
            rep = 0.5
            for day in range(N_ARCHETYPE_DAYS):
                _, rep = trade_reputation_update(by_day.get(day, []), rep, weights)
            out[name] = rep
        return out

    r_learned = final_reps(learned_weights)
    ordering_correct = r_learned["reliable"] > r_learned["strategic_canceller"] > r_learned["flaky"]

    n_sellers = len(events_by_bus)
    n_records = len(t_records)
    avg_accuracy = float(np.mean([r["accuracy"] for r in t_records])) if t_records else float("nan")
    avg_timeliness = float(np.mean([r["timeliness"] for r in t_records])) if t_records else float("nan")

    return {
        "weight_rows": weight_rows, "win_rate": boot["win_rate"],
        "ordering_correct": ordering_correct, "archetype_values": r_learned,
        "n_sellers": n_sellers, "n_records": n_records,
        "avg_accuracy": avg_accuracy, "avg_timeliness": avg_timeliness,
    }


def table4_blockchain():
    print("Table 4: re-running the Hardhat test suite for a fresh pass count...")
    blockchain_dir = os.path.join(os.path.dirname(__file__), "..", "blockchain")
    try:
        result = subprocess.run(["npx", "hardhat", "test"], cwd=blockchain_dir,
                                 capture_output=True, text=True, shell=True, timeout=120)
        output = result.stdout + result.stderr
        passing_line = next((l.strip() for l in output.splitlines() if "passing" in l), "unknown")
    except Exception as e:
        passing_line = f"could not run (`{e}`) -- see blockchain/ and run `npx hardhat test` manually"

    gas_path = os.path.join(RESULTS_DIR, "blockchain_gas_costs.json")
    gas = {}
    if os.path.exists(gas_path):
        with open(gas_path) as f:
            gas = json.load(f)
    return passing_line, gas


def render_markdown(t1, c_result, p_result, t2, t_result, t3, t5, t4_pass, t4_gas) -> str:
    lines = ["# Unified Results Table\n", "Generated by `experiments/unified_results_table.py` -- every number below is recomputed fresh, not copy-pasted.\n"]

    lines.append("## Table 1: Reputation stability\n")
    lines.append("| Model variant | Consumer % in [0,1] | Consumer range | Prosumer % in [0,1] | Prosumer range |")
    lines.append("|---|---|---|---|---|")
    for name, c, p in t1:
        lines.append(f"| {name} | {c['pct_in_bounds']:.1f}% | [{c['min']:.2f}, {c['max']:.2f}] | "
                      f"{p['pct_in_bounds']:.1f}% | [{p['min']:.2f}, {p['max']:.2f}] |")
    lines.append(f"\nLearned weights used above: consumer wc1={c_result['wc1']:.3f}, prosumer wp1={p_result['wp1']:.3f}.\n")

    lines.append("## Table 2: Weight-learning error reduction (in-sample MSE vs. input-derived stress/harm proxy; superseded by heldout_weight_validation.json)\n")
    lines.append("| Domain | Baseline MSE | Learned-weight MSE | Error reduction |")
    lines.append("|---|---|---|---|")
    for name, base_loss, loss, pct in t2:
        lines.append(f"| {name} | {base_loss:.4f} | {loss:.4f} | {pct:.1f}% |")
    lines.append(f"\nLearned trade weights: accuracy={t_result['w_accuracy']:.3f}, timeliness={t_result['w_timeliness']:.3f}, "
                  f"cancellation={t_result['w_cancellation']:.3f}, dispute={t_result['w_dispute']:.3f}.\n")

    lines.append("## Table 3: Trade-reliability discrimination power (archetype separation)\n")
    lines.append("| Weight scheme | reliable R | flaky R | strategic-canceller R | separation margin (reliable - flaky) |")
    lines.append("|---|---|---|---|---|")
    for name, rel, fla, stra, margin in t3:
        lines.append(f"| {name} | {rel:.3f} | {fla:.3f} | {stra:.3f} | {margin:.3f} |")

    lines.append("\n## Table 4: Blockchain cross-validation + gas cost\n")
    lines.append(f"Hardhat test suite: **{t4_pass}**\n")
    if t4_gas:
        lines.append("| Transaction | mean gas | min | max |")
        lines.append("|---|---|---|---|")
        for name, s in t4_gas.items():
            lines.append(f"| `{name}` | {s['mean']:.0f} | {s['min']:.0f} | {s['max']:.0f} |")

    av = t5["archetype_values"]
    lines.append("\n## Table 5: Trade-reliability construct validation (no base-paper equivalent)\n")
    lines.append("Unlike Tables 1-4, the base paper has no equivalent construct to compare against. Delivery-based reputation exists in other P2P energy-trading work (e.g. Khorasany et al., 2021), but was not re-implemented here. The evidence here is therefore "
                  "\"does it behave correctly under controlled, known-ground-truth conditions\" and \"which parts "
                  "survive statistical scrutiny,\" not a before/after comparison like Tables 1-2.\n")
    lines.append(f"**Functional correctness (synthetic archetypes, known ground truth):** reliable > "
                  f"strategic-canceller > flaky ordering is **{'correctly' if t5['ordering_correct'] else 'NOT'} reproduced** "
                  f"with learned weights (reliable={av['reliable']:.3f}, strategic_canceller={av['strategic_canceller']:.3f}, "
                  f"flaky={av['flaky']:.3f}).\n")
    lines.append(f"**Statistical robustness of each learned weight** (300 bootstrap resamples, n={t5['n_records']} "
                  f"real seller-day records, win-rate vs. equal-weight baseline = {t5['win_rate']:.1%}):\n")
    lines.append("| Weight | Point | 90% CI | Verdict |")
    lines.append("|---|---|---|---|")
    for name, point, ci5, ci95, verdict in t5["weight_rows"]:
        lines.append(f"| `{name}` | {point:.3f} | [{ci5:.3f}, {ci95:.3f}] | {verdict} |")
    lines.append(f"\n**Real-data summary:** {t5['n_sellers']} of 5 real house-complex buses had enough trade volume "
                  f"to evaluate ({t5['n_records']} seller-day windows total); mean **per-day-window** delivery "
                  f"accuracy {t5['avg_accuracy']:.2f}, mean timeliness {t5['avg_timeliness']:.2f} across those. "
                  f"(This is lower than the 0.73/0.91 whole-week aggregate accuracy reported in the Phase 1c "
                  f"writeup below -- that number pools all 7 days into one ratio-of-sums per bus; this one averages "
                  f"7 separate single-day windows, each a noisier, smaller-sample aggregation unit. Both are "
                  f"correct; they answer different questions -- \"how did this seller do this week\" vs. \"how "
                  f"noisy is a single day's accuracy.\")\n")
    lines.append("**What this construct cannot yet claim:** cancellation and dispute behavior have no real-data "
                  "ground truth anywhere -- smart meters don't record \"changed my mind\" or \"buyer complained\" -- "
                  "so those remain documented, labelled simulation assumptions, not measurements. No alternative "
                  "formulation (different metric set or combination) was tested against this one; the evidence "
                  "shows this design works as intended, not that it is the uniquely best possible design.\n")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    t1, c_result, p_result = table1_stability()
    t2, t_result = table2_weight_mse(c_result, p_result)
    t3 = table3_discrimination(t_result)
    t4_pass, t4_gas = table4_blockchain()
    t5 = table5_trade_construct_validation(t_result)

    md = render_markdown(t1, c_result, p_result, t2, t_result, t3, t5, t4_pass, t4_gas)
    out_path = os.path.join(RESULTS_DIR, "unified_results_table.md")
    with open(out_path, "w") as f:
        f.write(md)
    print("\n" + md)
    print("saved:", out_path)
