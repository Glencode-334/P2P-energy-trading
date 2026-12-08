"""
Comparative analysis and sensitivity experiments.

 gate       Comparative analysis of acceptance rules over 50 fresh synthetic populations:
            ranking, decisions, and what buyers experience under each rule.
 ablation   Random-forest gate with indicators removed.
 steepness  Sensitivity of the bounded consumer score to the hand-set k values.
 subscribe  Policy 2 / Policy 3 fulfilment over all 377 slots and 10 subscription levels.
 regime     Sign of the gate's grid effect over load level and seller size, on the
            CIGRE MV feeder and the CIGRE LV residential feeder.

Populations and gate are those of gate_population_robustness_experiment.py; every rule's
threshold is chosen by Youden's J on the same calibration fold as the gate's.
Baselines are rules in the style of cited schemes, not re-implementations of them.

Run from the project root: python experiments/comparative_analysis_experiment.py [part ...]
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

import pandapower as pp
import pandapower.networks as pn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.p2p_allocation import (
    BUS_ARCHETYPE_ASSIGNMENT, ELIGIBLE_SELLER_BUSES, bus_seed, policy_2_reliability_gated, policy_3_reassignment,
    fulfillment_rate, policy_3_fulfillment_rate)
from src.reliability_gate import CALIBRATION_SEEDS, run_calibration, score_seller, select_youdens_threshold
from src.reliability_prediction import FEATURE_COLS, TRAIN_FRACTION, events_to_window_records
from src.snapshot_selection import aggregate_offered_by_slot, build_snapshot_detail, generate_evaluation_trajectories
from src.trade_reliability import TradeWeights, window_reliability_score
from src.trade_simulator import ARCHETYPES, archetype_trades

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results", "comparative_analysis.json")
HIST = ["h_" + c for c in FEATURE_COLS]


def seller_frame(seller: str, archetype: str, seed: int, n_days: int = 30) -> pd.DataFrame:
    by_day: dict[int, list] = {}
    for e in archetype_trades(ARCHETYPES[archetype], n_days, seed=seed):
        by_day.setdefault(e.day, []).append(e)
    recs = {r.day: r for r in events_to_window_records(seller, by_day)}
    rows, ok, n, ema, cum = [], 0, 0, 0.5, []
    for d in sorted(recs):
        r, ev = recs[d], by_day[d]
        ok += sum((not e.cancelled) and e.delivered_kWh >= 0.9 * e.promised_kWh for e in ev)
        n += len(ev)
        ema = 0.5 * window_reliability_score(ev, TradeWeights(.25, .25, .25, .25))["score"] + 0.5 * ema
        f = [getattr(r, c) for c in FEATURE_COLS]
        cum.append(f)
        if d + 1 in recs:
            nx = by_day[d + 1]
            rows.append({"seller": seller, "archetype": archetype, "day": d, **dict(zip(FEATURE_COLS, f)),
                         **dict(zip(HIST, np.mean(cum, axis=0))), "label": r.label, "next_label": recs[d + 1].label,
                         "beta": (ok + 1) / (n + 2), "ema": ema,
                         "nx_prom": sum(e.promised_kWh for e in nx), "nx_n": len(nx),
                         "nx_short": sum(max(0.0, e.promised_kWh - e.delivered_kWh) for e in nx),
                         "nx_cancel": sum(e.cancelled for e in nx)})
    return pd.DataFrame(rows)


def calibration():
    df = pd.concat([seller_frame(f"{a}_seed{s}", a, s) for s in CALIBRATION_SEEDS for a in ARCHETYPES])
    df = df.sort_values(["seller", "day"], kind="stable").reset_index(drop=True)
    cut = df.groupby("seller")["day"].transform("size") * TRAIN_FRACTION
    first = df.groupby("seller").cumcount() < np.floor(cut)
    return df[first], df[~first]


def population(i):
    seed = (lambda b: bus_seed(b)) if i is None else (lambda b: 60000 + 1000 * i + b)
    return pd.concat([seller_frame(f"bus{b}", BUS_ARCHETYPE_ASSIGNMENT[b], seed(b)) for b in ELIGIBLE_SELLER_BUSES])


def clf_rule(model, cols):
    def make(tr):
        m = model.fit(tr[cols].to_numpy(), tr["next_label"])
        return lambda d: m.predict_proba(d[cols].to_numpy())[:, 1]
    return make


rf = lambda: RandomForestClassifier(n_estimators=100, max_depth=3, random_state=0)
RULES = {
    "persistence": lambda tr: (lambda d: d["label"].to_numpy().astype(float)),
    "beta_success_ratio": lambda tr: (lambda d: d["beta"].to_numpy()),
    "trade_score_ema": lambda tr: (lambda d: d["ema"].to_numpy()),
    "logistic": clf_rule(LogisticRegression(max_iter=1000), FEATURE_COLS),
    "gradient_boosting": clf_rule(GradientBoostingClassifier(random_state=0), FEATURE_COLS),
    "random_forest_gate": clf_rule(rf(), FEATURE_COLS),
    "random_forest_history": clf_rule(rf(), FEATURE_COLS + HIST),
}


def assess(d, s, th):
    y, a = d["next_label"].to_numpy(), s >= th
    acc = d[a]
    return {"auc": roc_auc_score(y, s), "accuracy": float(np.mean(a == y)),
            "brier": brier_score_loss(y, np.clip(s, 0, 1)),
            "false_reject": float(np.mean(~a[y == 1])), "false_accept": float(np.mean(a[y == 0])),
            "volume_kept": float(acc["nx_prom"].sum() / d["nx_prom"].sum()),
            "shortfall": float(acc["nx_short"].sum() / acc["nx_prom"].sum()) if len(acc) else np.nan,
            "cancel_rate": float(acc["nx_cancel"].sum() / acc["nx_n"].sum()) if len(acc) else np.nan}


def agg(rows):
    d = pd.DataFrame(rows)
    return {c: {"mean": float(d[c].mean()), "p5": float(d[c].quantile(.05)), "p95": float(d[c].quantile(.95))} for c in d}


def run_rules(rules):
    tr, sel = calibration()
    fitted = {k: f(tr) for k, f in rules.items()}
    th = {k: 0.5 if k == "persistence" else select_youdens_threshold(sel["next_label"], f(sel))["threshold"]
          for k, f in fitted.items()}
    main, pops = population(None), [population(i) for i in range(50)]
    out = {"thresholds": th, "main": {k: assess(main, f(main), th[k]) for k, f in fitted.items()}}
    raw = {k: [assess(p, f(p), th[k]) for p in pops] for k, f in fitted.items()}
    out["pop50"] = {k: agg(v) for k, v in raw.items()}
    return out, raw, (main, pops, fitted)


def part_gate():
    out, raw, (main, pops, fitted) = run_rules(RULES)
    g = raw["random_forest_gate"]
    out["gate_auc_wins_vs"] = {k: int(sum(a["auc"] > b["auc"] for a, b in zip(g, v))) for k, v in raw.items()}
    ng = [{"shortfall": p["nx_short"].sum() / p["nx_prom"].sum(), "cancel_rate": p["nx_cancel"].sum() / p["nx_n"].sum()}
          for p in pops]
    out["no_gate_pop50"] = agg(ng)
    out["no_gate_main"] = {"shortfall": float(main["nx_short"].sum() / main["nx_prom"].sum()),
                           "cancel_rate": float(main["nx_cancel"].sum() / main["nx_n"].sum())}
    th = out["thresholds"]["random_forest_gate"]
    allp = pd.concat(pops)
    allp["acc"] = fitted["random_forest_gate"](allp) >= th
    out["by_archetype_pop50"] = {a: {"accept_rate": float(x["acc"].mean()), "good_day_rate": float(x["next_label"].mean()),
                                     "shortfall": float(x["nx_short"].sum() / x["nx_prom"].sum())}
                                 for a, x in allp.groupby("archetype")}
    rng, diffs = np.random.default_rng(5), []
    parts = {b: x for b, x in main.groupby("seller")}
    s = {b: (fitted["random_forest_gate"](x), x["label"].to_numpy(), x["next_label"].to_numpy()) for b, x in parts.items()}
    while len(diffs) < 2000:
        pick = rng.choice(list(s), len(s))
        y = np.concatenate([s[b][2] for b in pick])
        if 0 < y.mean() < 1:
            diffs.append(roc_auc_score(y, np.concatenate([s[b][0] for b in pick]))
                         - roc_auc_score(y, np.concatenate([s[b][1] for b in pick])))
    out["main_auc_diff_seller_bootstrap90"] = [float(np.percentile(diffs, q)) for q in (5, 95)]
    m = rf().fit(calibration()[0][FEATURE_COLS].to_numpy(), calibration()[0]["next_label"])
    out["rf_importance"] = dict(zip(FEATURE_COLS, map(float, m.feature_importances_)))
    # pooled ROC curves for the figure
    from sklearn.metrics import roc_curve
    y = allp["next_label"]
    out["roc"] = {}
    for k, f in fitted.items():
        fp, tp, _ = roc_curve(y, f(allp))
        i = np.unique(np.linspace(0, len(fp) - 1, 120).astype(int))
        out["roc"][k] = [fp[i].tolist(), tp[i].tolist()]
    return out


def part_ablation():
    rules = {"all": clf_rule(rf(), FEATURE_COLS)}
    for c in FEATURE_COLS:
        rules["without_" + c] = clf_rule(rf(), [x for x in FEATURE_COLS if x != c])
        rules["only_" + c] = clf_rule(rf(), [c])
    return run_rules(rules)[0]


def part_steepness():
    from experiments.improved_experiment import BENCHMARK_KWH, gather_consumer_records
    from src.weight_optimizer import consumer_scores, measured_target
    rec, _ = gather_consumer_records()
    y, _ = measured_target(rec, ("voltage_sag_V",))
    rows = []
    for ki in (0.15, 0.5, 1, 2, 4, 8):
        for kc in (1, 3, 6):
            for w in (0.5, 1.0):
                s = consumer_scores(rec, w, BENCHMARK_KWH, ki, kc)
                rows.append({"k_I": ki, "k_C": kc, "wc1": w, "min": float(s.min()), "max": float(s.max()),
                             "sd": float(s.std()), "rho_pooled": float(pd.Series(s).corr(pd.Series(y), method="spearman"))})
    return rows


def slots_and_scores():
    cal = run_calibration()
    tr = generate_evaluation_trajectories()
    out = []
    for d, h, _ in aggregate_offered_by_slot(tr):
        sn = build_snapshot_detail(d, h, tr)
        out.append((d, h, sn.per_bus_offers_kWh, {b: score_seller(cal["model"], r) for b, r in sn.per_bus_feature_records.items()}))
    return cal["threshold"], out


def part_subscribe():
    th, slots = slots_and_scores()
    out = []
    for f in [round(x, 1) for x in np.arange(0.1, 1.01, 0.1)]:
        p2, p3 = [], []
        for d, h, o, s in slots:
            r2, _ = policy_2_reliability_gated(o, s, th, f"{d}-{h}", f)
            r3, _ = policy_3_reassignment(o, s, th, f"{d}-{h}", f)
            p2.append(fulfillment_rate(r2))
            p3.append(policy_3_fulfillment_rate(o, f, r3))
        out.append({"subscription": f, "n": len(p2), "p2_mean": float(np.mean(p2)), "p3_mean": float(np.mean(p3)),
                    "p3_p5": float(np.percentile(p3, 5)), "p3_p95": float(np.percentile(p3, 95)),
                    "p3_full_share": float(np.mean(np.array(p3) > 0.9999))})
    return out


def pf(net):
    pp.runpp(net, numba=False)
    v = net.res_bus["vm_pu"]
    return np.array([v.min(), v.max(), (net.res_line["pl_mw"].sum() + net.res_trafo["pl_mw"].sum()) * 1e3,
                     float((np.maximum(.95 - v, 0) ** 2 + np.maximum(v - 1.05, 0) ** 2).sum()),
                     net.res_trafo["loading_percent"].max(), net.res_ext_grid["p_mw"].sum()])


FIELDS = ["vmin", "vmax", "loss_kw", "jv", "trafo_pct", "import_mw"]


def sweep(net, gens, scale_to_mw, sizes, loads, slots, th):
    base_load = net.load[["p_mw", "q_mvar"]].copy()
    out = []
    for lam in loads:
        net.load[["p_mw", "q_mvar"]] = base_load * lam
        for n in sizes:
            D, M = [], []
            for d, h, o, s in slots:
                r = []
                for gate in (False, True):
                    for b, g in gens.items():
                        net.sgen.at[g, "p_mw"] = 0.0 if gate and s[b] < th else o[b] * n * scale_to_mw
                    r.append(pf(net))
                M.append(r[0])
                D.append(r[1] - r[0])
            D, M = np.array(D), np.array(M)
            out.append({"load_scale": lam, "households_per_seller": n,
                        "ungated": dict(zip(FIELDS, map(float, M.mean(0)))),
                        "delta": dict(zip(FIELDS, map(float, D.mean(0)))),
                        "loss_increase_share": float((D[:, 2] > 0).mean()), "n": len(D)})
    net.load[["p_mw", "q_mvar"]] = base_load
    return out


LV_BUSES = ["Bus R4", "Bus R6", "Bus R8", "Bus R11", "Bus R15", "Bus R16", "Bus R17", "Bus R18"]


def part_regime():
    th, slots = slots_and_scores()
    noon = [x for x in slots if x[1] == 12]
    mv = pn.create_cigre_network_mv(with_der="pv_wind")
    gens = {b: int(mv.sgen.index[mv.sgen.bus == b][0]) for b in ELIGIBLE_SELLER_BUSES}
    out = {"n_noon_slots": len(noon),
           "mv": sweep(mv, gens, 1e-3, [1, 50, 100, 250, 500, 1000], [0.1, 0.2, 0.4, 0.6, 0.8, 1.0], noon, th)}
    lv = pn.create_cigre_network_lv()
    name = {v: k for k, v in lv.bus["name"].items()}
    gl = {b: int(pp.create_sgen(lv, name[x], p_mw=0.0)) for b, x in zip(ELIGIBLE_SELLER_BUSES, LV_BUSES)}
    out["lv_seller_buses"] = dict(zip(map(str, ELIGIBLE_SELLER_BUSES), LV_BUSES))
    out["lv_total_load_mw"] = float(lv.load.p_mw.sum())
    out["lv"] = sweep(lv, gl, 1e-3, [1, 2, 5, 10, 15, 20], [0.1, 0.2, 0.4, 0.6, 0.8, 1.0], noon, th)
    out["lv_full"] = sweep(lv, gl, 1e-3, [1], [1.0], slots, th)
    return out


if __name__ == "__main__":
    out = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    for p in sys.argv[1:] or ["gate", "ablation", "steepness", "subscribe", "regime"]:
        out[p] = globals()["part_" + p]()
        with open(RESULTS, "w") as f:
            json.dump(out, f, indent=1)
        print("done", p, flush=True)
