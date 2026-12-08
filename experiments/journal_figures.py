"""Figures for the extended (journal) paper, drawn from results/*.json.

Run from the project root: python experiments/journal_figures.py [output_dir]
(default output: results/journal_figures/)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "journal_figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#111111", "#e87ba4"]
load = lambda n: json.load(open(os.path.join(ROOT, "results", n)))
J = load("comparative_analysis.json")


def save(f, n):
    f.savefig(os.path.join(OUT, n), dpi=220, bbox_inches="tight")
    plt.close(f)


def box(a, x, y, w, h, t, fc="white", fs=8.5, bold=False):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333", lw=.9))
    a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arr(a, p, q, t=None, dx=0, dy=0, ls="-"):
    a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=.9, color="#333", ls=ls))
    if t:
        a.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, t, fontsize=7.5, ha="center", va="center", style="italic",
               bbox=dict(fc="white", ec="none", pad=.6))


# ---- architecture
f, a = plt.subplots(figsize=(10, 5.4)); a.set(xlim=(0, 14), ylim=(0, 8)); a.axis("off")
for y, t, c in ((6.45, "Data layer", "#eef4fc"), (4.75, "Scoring layer", "#eaf7f1"), (3.05, "Decision layer", "#fdf5e2"), (1.35, "Execution and\nevaluation layer", "#f1effa"), (-.05, "Ledger layer", "#f3f3f3")):
    h = 1.35 if y > 1 else 1.1
    a.add_patch(FancyBboxPatch((.1, y), 13.8, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=c, ec="none"))
    a.text(.3, y + h / 2, t, fontsize=8.5, weight="bold", va="center")
box(a, 2.8, 6.7, 2.7, .85, "Consumer meters\nV, I, energy (5 min)"); box(a, 6.1, 6.7, 2.9, .85, "Prosumer profiles\nimport, export (15 min)"); box(a, 9.9, 6.7, 3.5, .85, "Trade records: commit,\ndeliver, cancel, dispute")
box(a, 2.8, 5., 2.7, .85, "Impedance estimate\n$\\hat Z$ and own drop"); box(a, 6.1, 5., 2.9, .85, "Bounded grid score\n$R_c$, $R_p \\in [0,1]$"); box(a, 9.9, 5., 3.5, .85, "Trade-reliability score\n$R_{trade} \\in [0,1]$")
box(a, 6.1, 3.3, 2.9, .85, "Reputation-based\nprice"); box(a, 9.9, 3.3, 3.5, .85, "Random-forest gate\naccept if $p_k \\geq \\theta^*$")
box(a, 2.8, 1.6, 2.7, .85, "AC power flow\nV, loading, losses"); box(a, 6.1, 1.6, 2.9, .85, "Physical dispatch\ninject or curtail"); box(a, 9.9, 1.6, 3.5, .85, "Settlement ledger\ncredit, unmet, reassign")
box(a, 6.1, .1, 2.9, .75, "GridReputation.sol"); box(a, 9.9, .1, 3.5, .75, "TradeReliability.sol")
for p, q in (((4.15, 6.7), (4.15, 5.87)), ((7.55, 6.7), (7.55, 5.87)), ((11.65, 6.7), (11.65, 5.87)), ((5.5, 5.42), (6.08, 5.42)), ((7.55, 5.), (7.55, 4.17)), ((11.65, 5.), (11.65, 4.17)), ((11.65, 3.3), (11.65, 2.47)), ((10.2, 3.3), (8.7, 2.47)), ((6.1, 2.02), (5.52, 2.02))):
    arr(a, p, q)
for x, y0 in ((13.65, 5.4), (9.3, 5.4)):
    a.plot([x - (.25 if x > 13 else .3), x, x], [y0, y0, .5], ls="--", lw=.8, color="#555"); arr(a, (x, .5), (x - (.23 if x > 13 else .28), .5), ls="--")
save(f, "arch.png")

# ---- daily workflow (sequence diagram)
f, a = plt.subplots(figsize=(10, 5)); L = ["Seller", "Buyer", "Meter / oracle", "Off-chain engine", "Smart contracts", "Feeder"]
X = np.arange(6) * 2.3; a.set(xlim=(-1.2, 12.8), ylim=(-11.4, 1)); a.axis("off")
for x, t in zip(X, L):
    box(a, x - 1., 0, 2., .75, t, "#eef4fc", 8, True); a.plot([x, x], [0, -11.2], color="#999", lw=.7, ls=":")
S = [(2, 3, "day T readings"), (3, 4, "submitScore (bounded indicators)"), (3, 3, "build 4 indicators of day T; gate gives $p_k$"), (0, 4, "day T+1: commitTrade"), (3, 5, "accepted: inject offer; rejected: 0"), (3, 1, "credit; unmet demand reassigned (Policy 3)"), (0, 4, "confirmDelivery / cancelTrade"), (1, 4, "raiseDispute (optional)"), (3, 4, "commitWindowUpdate"), (4, 3, "updated reputation, price")]
for i, (p, q, t) in enumerate(S):
    y = -1 - i * 1.07
    if p == q: a.text(X[p], y, f"{i+1}. {t}", fontsize=8, ha="center", va="center", bbox=dict(fc="#fdf5e2", ec="#333", lw=.6, pad=2.5))
    else:
        arr(a, (X[p], y), (X[q], y)); a.text((X[p] + X[q]) / 2, y + .16, f"{i+1}. {t}", fontsize=7.8, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=.4))
save(f, "workflow.png")

# ---- impedance and ranks
f, (a, b) = plt.subplots(1, 2, figsize=(9, 3)); z = load("network_position.json")["impedance_by_household"]
c = a.bar(["H" + k for k in z], [v["z_ohm"] for v in z.values()], color=C[0]); a.bar_label(c, fmt="%.2f", fontsize=7.5); a.set(ylabel="estimated impedance (Ω)", title="(a) Impedance per household")
n = load("rank_levels.json")["rank_levels_network_position"]["calib_0.5_step_1.0"]; ks = ["current_only_v2", "equal_v2", "consumption_only_v2", "drop_only", "drop_plus_consumption", "location_only_diagnostic"]; x = np.arange(6)
for o, k, col, l in ((-.2, "pooled", C[0], "pooled household-days"), (.2, "participant_means", C[2], "household averages (n = 8)")):
    q = b.bar(x + o, [n[i][k] for i in ks], .4, color=col, label=l); b.bar_label(q, fmt="%+.2f", fontsize=6)
b.axhline(0, color="k", lw=.7); b.set_xticks(x, ["peak\ncurrent", "equal\nweights", "consump-\ntion", "own\ndrop", "drop +\ncons.", "Z\nalone"], fontsize=7.5); b.set(ylim=(-.65, 1.1), ylabel="Spearman ρ", title="(b) Rank agreement with voltage sag"); b.legend(fontsize=7, frameon=False, loc="upper left"); f.tight_layout(); save(f, "impedance.png")

# ---- ROC + buyer outcome
G = J["gate"]; N = {"persistence": "Persistence", "beta_success_ratio": "Beta success ratio", "trade_score_ema": "Trade score (EMA)", "logistic": "Logistic regression", "gradient_boosting": "Gradient boosting", "random_forest_gate": "RF gate (this work)", "random_forest_history": "RF + history"}
col = dict(zip(N, [C[4], C[2], C[1], C[3], C[6], C[5], C[0]]))
f, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.7))
for k in N: a.plot(*G["roc"][k], label=f"{N[k]} ({G['pop50'][k]['auc']['mean']:.3f})", color=col[k], lw=2.2 if k == "random_forest_gate" else 1.1)
a.plot([0, 1], [0, 1], ":", color="#999", lw=.8); a.set(xlabel="false-positive rate", ylabel="true-positive rate", title="(a) ROC, 50 populations pooled (mean AUC)"); a.legend(fontsize=7, frameon=False, loc="lower right")
ng = G["no_gate_pop50"]["shortfall"]["mean"] * 100; b.plot(100, ng, "X", color="#777", ms=9); b.annotate("No gate", (100, ng), (-8, -3), textcoords="offset points", fontsize=7.5, ha="right")
off = {"persistence": (6, 3), "beta_success_ratio": (-4, -12), "trade_score_ema": (-2, -12), "logistic": (8, 6), "gradient_boosting": (10, -3), "random_forest_gate": (8, -12), "random_forest_history": (-12, 8)}
for k in N:
    v = G["pop50"][k]; x, y = v["volume_kept"]["mean"] * 100, v["shortfall"]["mean"] * 100; b.plot(x, y, "o", color=col[k], ms=8 if k == "random_forest_gate" else 6, label=N[k])
b.set(xlabel="promised energy kept in the market (%)", ylabel="undelivered share of accepted energy (%)", title="(b) Buyer protection against market volume", ylim=(0, 26), xlim=(15, 105)); b.legend(fontsize=7, frameon=False, loc="center right"); f.tight_layout(); save(f, "rules.png")

# ---- subscription
s = J["subscribe"]; f, a = plt.subplots(figsize=(4.4, 2.8)); x = [r["subscription"] * 100 for r in s]
a.fill_between(x, [r["p3_p5"] * 100 for r in s], [r["p3_p95"] * 100 for r in s], color=C[0], alpha=.15, lw=0, label="Policy 3, 5-95% of slots"); a.plot(x, [r["p3_mean"] * 100 for r in s], "o-", color=C[0], ms=4, label="Policy 3 (reassign), mean"); a.plot(x, [r["p2_mean"] * 100 for r in s], "s--", color=C[4], ms=4, label="Policy 2 (curtail), mean")
a.set(xlabel="subscription level (%)", ylabel="buyer fulfillment (%)", ylim=(0, 105)); a.legend(fontsize=7, frameon=False, loc="lower left"); save(f, "subscription.png")

# ---- regime maps
f, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
for a, k, t in ((ax[0], "mv", "(a) CIGRE MV feeder"), (ax[1], "lv", "(b) CIGRE LV network, residential feeder")):
    R = J["regime"][k]; ls = sorted({r["load_scale"] for r in R}); ns = sorted({r["households_per_seller"] for r in R}); M = np.array([[next(r for r in R if r["load_scale"] == l and r["households_per_seller"] == q) for q in ns] for l in ls])
    P = np.vectorize(lambda r: 100 * r["delta"]["loss_kw"] / r["ungated"]["loss_kw"])(M)
    im = a.imshow(P, origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0, -80, 80), aspect="auto")
    for i in range(len(ls)):
        for j in range(len(ns)): a.text(j, i, f"{P[i,j]:+.1f}", ha="center", va="center", fontsize=7.5, color="white" if abs(P[i, j]) > 45 else "black")
    a.set_xticks(range(len(ns)), ns); a.set_yticks(range(len(ls)), [f"{int(l*100)}" for l in ls]); a.set(xlabel="households per seller", ylabel="feeder load (% of published)", title=t)
    for sp in a.spines.values(): sp.set_visible(False)
    a.tick_params(length=0)
f.colorbar(im, ax=ax, label="change in losses from gating (%)", fraction=.025, pad=.02); save(f, "regime.png")

# ---- grid scatter + daily fulfilment
sl = load("stage4f_population_scan.json")["slots"]; rej = [sum(q["per_bus_offers_kWh"][str(b)] for b in q["headline"]["rejected_buses"]) for q in sl]; dl = [(q["headline"]["physical"]["Policy2"]["total_losses_mw"] - q["headline"]["physical"]["MSB"]["total_losses_mw"]) * 1e3 for q in sl]
f, (a, b) = plt.subplots(1, 2, figsize=(9, 2.9)); a.plot(rej, dl, ".", ms=3, color=C[0]); a.set(xlabel="rejected energy (kWh per hour)", ylabel="extra losses (kW)", title="(a) Losses against rejected energy")
d = sorted({q["day"] for q in sl}); b.plot(d, [100 * np.mean([q["headline"]["fulfillment"]["Policy2"] for q in sl if q["day"] == i]) for i in d], "o-", ms=3, color=C[0], label="Policy 2"); b.axhline(100, ls="--", color="#777", lw=1, label="MSB and Policy 0"); b.set(xlabel="day", ylabel="buyer fulfillment (%)", ylim=(0, 108), title="(b) Daily fulfillment, full subscription"); b.legend(fontsize=7.5, frameon=False, loc="lower left"); f.tight_layout(); save(f, "gridscan.png")

# ---- gas
g, q = load("blockchain_gas_costs.json"), load("blockchain_gas_scaling.json"); f, (a, b) = plt.subplots(1, 2, figsize=(9, 2.6)); c = a.barh(list(g)[::-1], [g[k]["mean"] / 1e3 for k in list(g)[::-1]], color=C[0]); a.bar_label(c, fmt="%.1f", fontsize=8); a.set(xlabel="mean gas (thousand)", title="(a) Gas per call", xlim=(0, 150))
n = np.array([r["windowSize"] for r in q["results"]]); b.plot(n, [r["gasUsed"] / 1e3 for r in q["results"]], "o", color=C[0], label="measured"); b.plot(n, (q["fit"]["intercept"] + q["fit"]["slope"] * n) / 1e3, "-", color=C[4], lw=1, label="linear fit"); b.set(xlabel="trades in window", ylabel="gas (thousand)", title="(b) First window update"); b.legend(fontsize=8, frameon=False); f.tight_layout(); save(f, "gas.png")
