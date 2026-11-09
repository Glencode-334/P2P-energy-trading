"""
Acceptance tests for the network-position term (src/network_position.py)
and its weight fitting (src/weight_optimizer.py network_* functions).
Plain assertion-based script, matching the existing Stage 1-4 convention.
Uses synthetic voltage/current series with a known impedance.

Run from the project root: python -I tests/test_network_position.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.network_position import (
    voltage_steps, estimate_network_impedance, ConsumerParamsNetwork,
    consumer_indicators_network, consumer_score_network,
)
from src.weight_optimizer import (
    network_scores, fit_drop_ref, fit_network_weights_measured, cross_validate_network_weights, measured_target,
)

_checks_run = 0


def check(name: str, condition: bool, detail: str = ""):
    global _checks_run
    _checks_run += 1
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def expect_value_error(name: str, fn):
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except ValueError:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of ValueError: {e}")


def synthetic_vi(z_ohm: float, n: int = 2000, upstream_with_load: float = 0.0, phases=("1",), seed: int = 0):
    """Voltage = 230 - z*I + upstream drift, 5-minute intervals. upstream_with_load
    adds a slow neighbour-driven sag that tracks this household's own slow load
    cycle -- the confound that a level regression folds into z."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=n, freq="5min")
    frames = []
    for p in phases:
        slow = 5 + 4 * np.sin(np.arange(n) / 288 * 2 * np.pi)                 # daily cycle (A)
        steps = rng.choice([0.0, 0.0, 0.0, 2.0, 4.0], size=n) * rng.integers(0, 2, size=n)
        i = slow + steps + rng.normal(0, 0.05, n)
        upstream = -upstream_with_load * slow + rng.normal(0, 0.05, n)        # neighbours peak with us
        v = 230 - z_ohm * i + upstream
        frames.append(pd.DataFrame({"timestamp": t, "phase": p, "v": v, "i": i}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
print("=== 1. Impedance estimation ===")
vi = synthetic_vi(0.6)
est = estimate_network_impedance(vi)
check("recovers a known impedance from current steps", abs(est["z_ohm"] - 0.6) < 0.03, f"got {est['z_ohm']:.3f}")
check("reports how many steps it used", est["n_steps"] > 100)

vi_conf = synthetic_vi(0.6, upstream_with_load=1.0)
lvl = -np.polyfit(vi_conf["i"], vi_conf["v"], 1)[0]
est_conf = estimate_network_impedance(vi_conf)
check("level regression is biased by neighbour load that tracks our own (the confound)", lvl > 0.9,
      f"level slope {lvl:.3f}")
check("first-difference estimate is not fooled by that confound", abs(est_conf["z_ohm"] - 0.6) < 0.05,
      f"got {est_conf['z_ohm']:.3f}")

vi3 = synthetic_vi(0.8, phases=("1", "2", "3"))
check("three-phase: per-phase steps are pooled and recover the impedance",
      abs(estimate_network_impedance(vi3)["z_ohm"] - 0.8) < 0.04)

gappy = vi.copy()
gappy.loc[gappy.index % 2 == 1, "timestamp"] += pd.Timedelta("1min")   # every pair now 4 or 6 minutes apart
check("pairs not exactly one interval apart are not treated as steps", len(voltage_steps(gappy)) == 0)
expect_value_error("too few qualifying steps raises", lambda: estimate_network_impedance(vi, min_step_A=50.0))

flat = vi.assign(i=5.0)
expect_value_error("a constant current (no steps) raises rather than guessing", lambda: estimate_network_impedance(flat))


# ---------------------------------------------------------------------------
print("\n=== 2. Network-position score ===")
p = ConsumerParamsNetwork(drop_ref=4.0)
t_drop, _ = consumer_indicators_network(10.0, 5.0, 0.4, 5.0, p)
check("own drop equal to drop_ref gives a neutral 0.5 term", np.isclose(t_drop, 0.5))
t_lo, _ = consumer_indicators_network(10.0, 5.0, 0.2, 5.0, p)
t_hi, _ = consumer_indicators_network(10.0, 5.0, 0.8, 5.0, p)
check("same current at a weaker connection point (higher Z) scores worse", t_hi < t_drop < t_lo)
check("same Z, higher peak current scores worse",
      consumer_indicators_network(20.0, 5.0, 0.4, 5.0, p)[0] < t_drop)
scores = [consumer_score_network(ip, e, z, 5.0, ConsumerParamsNetwork(w_drop=w, w_consumption=1 - w))
          for ip in (0.1, 10, 80) for e in (0.1, 5, 40) for z in (0.01, 0.5, 5) for w in (0, 0.3, 1)]
check("score stays in [0, 1] over extreme inputs (convex combination of bounded terms)",
      min(scores) >= 0 and max(scores) <= 1)
expect_value_error("weights that do not sum to 1 are rejected",
                   lambda: consumer_score_network(10, 5, 0.4, 5.0, ConsumerParamsNetwork(w_drop=0.7, w_consumption=0.7)))


# ---------------------------------------------------------------------------
print("\n=== 3. Fitting and held-out evaluation ===")
rng = np.random.default_rng(1)
records = []
for h, z in zip(range(1, 7), (0.2, 0.3, 0.5, 0.8, 1.0, 1.2)):
    for d in range(8):
        ip = float(rng.uniform(4, 16))
        records.append({"home_id": h, "date": d, "z_ohm": z, "peak_current_A": ip,
                        "daily_energy_kWh": float(rng.uniform(3, 9)),
                        "voltage_sag_V": float(z * ip + rng.normal(0, 0.3))})   # sag driven by own drop
check("drop_ref is the mean own drop", np.isclose(fit_drop_ref(records), np.mean([r["z_ohm"] * r["peak_current_A"] for r in records])))
fit = fit_network_weights_measured(records, 5.0, ("voltage_sag_V",))
check("fit has the bootstrap_pipeline contract", set(fit) == {"w_drop", "w_consumption", "loss", "baseline_loss"})
check("when sag is driven by own drop, the fit puts most weight on the drop term", fit["w_drop"] >= 0.7, f"w_drop={fit['w_drop']}")
y, _ = measured_target(records, ("voltage_sag_V",))
s = network_scores(records, 1.0, 5.0, fit_drop_ref(records))
check("drop-only score ranks records with the sag target when sag is driven by own drop",
      pd.Series(s).corr(pd.Series(y), method="spearman") > 0.8)

cv = cross_validate_network_weights(records, 5.0, ("voltage_sag_V",))
check("held-out: one fold per household, every record scored once",
      cv["n_folds"] == 6 and cv["n_records"] == len(records))
held = 4
pert = [dict(r, voltage_sag_V=r["voltage_sag_V"] * 10, z_ohm=r["z_ohm"] * 3) if r["home_id"] == held else r
        for r in records]
f1 = next(f for f in cv["folds"] if f["held_out"] == held)
f2 = next(f for f in cross_validate_network_weights(pert, 5.0, ("voltage_sag_V",))["folds"] if f["held_out"] == held)
check("held-out household's data does not change that fold's learned weight", f1["w_drop"] == f2["w_drop"])
check("held-out household's data does not change that fold's drop_ref", f1["drop_ref"] == f2["drop_ref"])
check("held-out household is actually scored (its own data changes its test error)",
      f1["test_learned_mse"] != f2["test_learned_mse"])

print(f"\n{_checks_run} checks run, all passed.")
