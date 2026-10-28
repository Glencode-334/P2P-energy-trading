"""
Acceptance tests for the held-out weight validation in src/weight_optimizer.py
(consumer_target / prosumer_target / trade_target and cross_validate_*).
Plain assertion-based script, matching the existing Stage 1-4 convention.
Uses small synthetic records so it runs without loading the raw datasets.

Run from the project root: python -I tests/test_weight_validation.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.weight_optimizer import (
    _apply_minmax, _fit_minmax, consumer_target, prosumer_target, trade_target,
    consumer_scores, consumer_stress_components, trade_harm_index,
    optimize_consumer_weights, optimize_trade_weights,
    cross_validate_consumer_weights, cross_validate_prosumer_weights, cross_validate_trade_weights,
    measured_target, fit_consumer_weights_measured, fit_prosumer_weights_measured,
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


rng = np.random.default_rng(42)
consumer_records = [{"home_id": h, "peak_current_A": float(rng.uniform(3, 25)),
                     "daily_energy_kWh": float(rng.uniform(2, 15))}
                    for h in range(1, 6) for _ in range(8)]
prosumer_records = []
for d in range(6):
    day = [{"bus": b, "date": d, "EE": float(rng.uniform(0.1, 6)), "EI": float(rng.uniform(0.5, 8))} for b in (3, 7, 8, 10)]
    for r in day:
        r["m_k"] = r["EE"] * r["bus"]
    mk_avg = float(np.mean([r["m_k"] for r in day]))
    for r in day:
        r["m_k_avg"] = mk_avg
    prosumer_records.extend(day)
trade_records = [{"day": d, "accuracy": float(rng.uniform(0.2, 1)), "timeliness": float(rng.uniform(0.2, 1)),
                  "cancellation_rate": float(rng.uniform(0, 0.4)), "dispute_rate": float(rng.uniform(0, 0.2))}
                 for d in range(5) for _ in range(3)]


# ---------------------------------------------------------------------------
# 1. Min-max helpers
# ---------------------------------------------------------------------------
print("=== 1. Min-max helpers ===")
v = np.array([2.0, 4.0, 6.0])
check("fit/apply on the same data is plain min-max normalization",
      np.allclose(_apply_minmax(v, _fit_minmax(v)), [0.0, 0.5, 1.0]))
check("held-out values outside the fitted range are clipped to [0, 1]",
      np.allclose(_apply_minmax(np.array([0.0, 4.0, 10.0]), (2.0, 6.0)), [0.0, 0.5, 1.0]))
check("a constant fitted range maps everything to 0 (no division by zero)",
      np.allclose(_apply_minmax(np.array([1.0, 5.0]), (3.0, 3.0)), [0.0, 0.0]))


# ---------------------------------------------------------------------------
# 2. Target construction matches the documented definition
# ---------------------------------------------------------------------------
print("\n=== 2. Target construction ===")
ip_safe, energy_safe = 12.0, 8.0
y, scale = consumer_target(consumer_records, ip_safe, energy_safe)
oc = np.array([consumer_stress_components(r["peak_current_A"], r["daily_energy_kWh"], ip_safe, energy_safe)[0]
               for r in consumer_records])
ov = np.array([consumer_stress_components(r["peak_current_A"], r["daily_energy_kWh"], ip_safe, energy_safe)[1]
               for r in consumer_records])
manual = 1 - (0.5 * (oc - oc.min()) / (oc.max() - oc.min()) + 0.5 * (ov - ov.min()) / (ov.max() - ov.min()))
check("consumer_target equals 1 - (0.5*minmax(overcurrent) + 0.5*minmax(overconsumption))", np.allclose(y, manual))
check("consumer_target returns the fitted scale it used", scale == ((oc.min(), oc.max()), (ov.min(), ov.max())))
y2, _ = consumer_target(consumer_records, ip_safe, energy_safe, scale)
check("passing the fitted scale back in reproduces the same target", np.allclose(y, y2))
check("consumer target is in [0, 1]", y.min() >= 0 and y.max() <= 1)

harm = np.array([trade_harm_index(r["accuracy"], r["timeliness"], r["cancellation_rate"], r["dispute_rate"])
                 for r in trade_records])
yt, _ = trade_target(trade_records)
check("trade_target equals 1 - minmax(harm index)", np.allclose(yt, 1 - (harm - harm.min()) / (harm.max() - harm.min())))
yp, _ = prosumer_target(prosumer_records, mk_safe=10.0, import_deficit_safe=1.0)
check("prosumer target is in [0, 1]", yp.min() >= 0 and yp.max() <= 1)

fit = optimize_consumer_weights(consumer_records, 5.0, ip_safe, energy_safe)
check("optimize_consumer_weights loss equals MSE of consumer_scores against consumer_target",
      np.isclose(fit["loss"], np.mean((consumer_scores(consumer_records, fit["wc1"], 5.0) - y) ** 2)))
check("optimize_consumer_weights return keys unchanged (bootstrap_pipeline depends on them)",
      set(fit) == {"wc1", "wc2", "loss", "baseline_loss", "w_grid", "losses"})
check("optimize_trade_weights return keys unchanged",
      set(optimize_trade_weights(trade_records, n_samples=200))
      == {"w_accuracy", "w_timeliness", "w_cancellation", "w_dispute", "loss", "baseline_loss"})


# ---------------------------------------------------------------------------
# 3. Cross-validation bookkeeping
# ---------------------------------------------------------------------------
print("\n=== 3. Cross-validation bookkeeping ===")
cv_c = cross_validate_consumer_weights(consumer_records, 5.0)
cv_p = cross_validate_prosumer_weights(prosumer_records)
cv_t = cross_validate_trade_weights(trade_records, n_samples=500)
for name, cv, records, n_groups in [("consumer", cv_c, consumer_records, 5), ("prosumer", cv_p, prosumer_records, 4),
                                    ("trade", cv_t, trade_records, 5)]:
    check(f"{name}: one fold per group", cv["n_folds"] == n_groups == len(cv["folds"]))
    check(f"{name}: every record is scored exactly once",
          cv["n_records"] == len(records) == sum(f["n_test"] for f in cv["folds"]))
    pooled = sum(f["test_learned_mse"] * f["n_test"] for f in cv["folds"]) / cv["n_records"]
    check(f"{name}: pooled held-out MSE is the record-weighted mean of fold MSEs", np.isclose(pooled, cv["heldout_learned_mse"]))
    pooled_b = sum(f["test_baseline_mse"] * f["n_test"] for f in cv["folds"]) / cv["n_records"]
    check(f"{name}: pooled baseline MSE is the record-weighted mean of fold MSEs", np.isclose(pooled_b, cv["heldout_baseline_mse"]))
    check(f"{name}: held-out groups are exactly the distinct groups",
          sorted(map(str, (f["held_out"] for f in cv["folds"]))) == sorted(map(str, {r[{'consumer': 'home_id', 'prosumer': 'bus', 'trade': 'day'}[name]] for r in records})))

expect_value_error("leave-one-group-out with a single group raises",
                   lambda: cross_validate_consumer_weights([dict(r, home_id=1) for r in consumer_records], 5.0))


# ---------------------------------------------------------------------------
# 4. No leakage: changing the held-out group's data must not change what was
#    learned in that fold -- only how it scores.
# ---------------------------------------------------------------------------
print("\n=== 4. No leakage from the held-out group ===")
held = 3
perturbed = [dict(r, peak_current_A=r["peak_current_A"] * 3, daily_energy_kWh=r["daily_energy_kWh"] * 3)
             if r["home_id"] == held else r for r in consumer_records]
cv_c2 = cross_validate_consumer_weights(perturbed, 5.0)
f1 = next(f for f in cv_c["folds"] if f["held_out"] == held)
f2 = next(f for f in cv_c2["folds"] if f["held_out"] == held)
check("consumer: held-out household's data does not change that fold's learned weight", f1["wc1"] == f2["wc1"])
check("consumer: held-out household's data does not change that fold's training loss",
      f1["train_learned_mse"] == f2["train_learned_mse"])
check("consumer: held-out household's data does change its own test score (it is actually being scored)",
      f1["test_learned_mse"] != f2["test_learned_mse"])

held_bus = 8
perturbed_p = [dict(r, EE=r["EE"] * 4, m_k=r["m_k"] * 4) if r["bus"] == held_bus else r for r in prosumer_records]
cv_p2 = cross_validate_prosumer_weights(perturbed_p)
g1 = next(f for f in cv_p["folds"] if f["held_out"] == held_bus)
g2 = next(f for f in cv_p2["folds"] if f["held_out"] == held_bus)
check("prosumer: held-out bus's data does not change that fold's learned weight", g1["wp1"] == g2["wp1"])

held_day = 2
perturbed_t = [dict(r, accuracy=0.0, timeliness=0.0) if r["day"] == held_day else r for r in trade_records]
cv_t2 = cross_validate_trade_weights(perturbed_t, n_samples=500)
h1 = next(f for f in cv_t["folds"] if f["held_out"] == held_day)
h2 = next(f for f in cv_t2["folds"] if f["held_out"] == held_day)
check("trade: held-out day's data does not change that fold's learned weights", h1["weights"] == h2["weights"])


# ---------------------------------------------------------------------------
# 5. Baseline is genuinely the 0.5/0.5 score
# ---------------------------------------------------------------------------
print("\n=== 5. Baseline definition ===")
train = [r for r in consumer_records if r["home_id"] != 1]
test = [r for r in consumer_records if r["home_id"] == 1]
ips = np.array([r["peak_current_A"] for r in train])
ens = np.array([r["daily_energy_kWh"] for r in train])
ip_s, en_s = ips.mean() + ips.std(), ens.mean() + ens.std()
_, sc = consumer_target(train, ip_s, en_s)
yt1, _ = consumer_target(test, ip_s, en_s, sc)
expected_base = float(np.mean((consumer_scores(test, 0.5, 5.0) - yt1) ** 2))
check("consumer fold 1 baseline MSE is the 0.5/0.5 score against train-fitted held-out target",
      np.isclose(next(f for f in cv_c["folds"] if f["held_out"] == 1)["test_baseline_mse"], expected_base))

# ---------------------------------------------------------------------------
# 6. Measured (non-proxy) targets
# ---------------------------------------------------------------------------
print("\n=== 6. Measured targets ===")
for r in consumer_records:
    r["voltage_sag_V"] = float(rng.uniform(3, 20))
for r in prosumer_records:
    r["rise_per_household_pu"] = float(rng.uniform(0, 1e-4))
    r["sag_per_household_pu"] = float(rng.uniform(0, 1e-4))

ym, sc_m = measured_target(consumer_records, ("voltage_sag_V",))
sag = np.array([r["voltage_sag_V"] for r in consumer_records])
check("single-key measured target is 1 - minmax(stress)", np.allclose(ym, 1 - (sag - sag.min()) / (sag.max() - sag.min())))
yp2, _ = measured_target(prosumer_records, ("rise_per_household_pu", "sag_per_household_pu"))
rise = np.array([r["rise_per_household_pu"] for r in prosumer_records])
psag = np.array([r["sag_per_household_pu"] for r in prosumer_records])
check("two-key measured target averages the separately min-max scaled components",
      np.allclose(yp2, 1 - 0.5 * ((rise - rise.min()) / np.ptp(rise) + (psag - psag.min()) / np.ptp(psag))))
check("measured target does not depend on the score's inputs",
      np.allclose(ym, measured_target([dict(r, peak_current_A=99.0, daily_energy_kWh=0.1) for r in consumer_records],
                                      ("voltage_sag_V",))[0]))
expect_value_error("measured target rejects missing (NaN) stress values",
                   lambda: measured_target([dict(consumer_records[0], voltage_sag_V=float("nan"))] + consumer_records[1:],
                                           ("voltage_sag_V",)))

fm = fit_consumer_weights_measured(consumer_records, 5.0, ("voltage_sag_V",))
check("fit_consumer_weights_measured has the bootstrap_pipeline contract", set(fm) == {"wc1", "wc2", "loss", "baseline_loss"})
check("fit_consumer_weights_measured loss is the MSE at its chosen weight",
      np.isclose(fm["loss"], np.mean((consumer_scores(consumer_records, fm["wc1"], 5.0) - ym) ** 2)))
check("fit_consumer_weights_measured baseline is the 0.5/0.5 MSE",
      np.isclose(fm["baseline_loss"], np.mean((consumer_scores(consumer_records, 0.5, 5.0) - ym) ** 2)))
check("learned loss never exceeds baseline in-sample (baseline is on the grid)", fm["loss"] <= fm["baseline_loss"])
fpm = fit_prosumer_weights_measured(prosumer_records, ("rise_per_household_pu", "sag_per_household_pu"))
check("fit_prosumer_weights_measured has the bootstrap_pipeline contract", set(fpm) == {"wp1", "wp2", "loss", "baseline_loss"})

cv_m = cross_validate_consumer_weights(consumer_records, 5.0, target_keys=("voltage_sag_V",))
check("measured-target CV scores every record exactly once", cv_m["n_records"] == len(consumer_records))
pert_m = [dict(r, voltage_sag_V=r["voltage_sag_V"] * 5) if r["home_id"] == held else r for r in consumer_records]
fa = next(f for f in cv_m["folds"] if f["held_out"] == held)
fb = next(f for f in cross_validate_consumer_weights(pert_m, 5.0, target_keys=("voltage_sag_V",))["folds"]
          if f["held_out"] == held)
check("measured-target CV: held-out household's target does not change that fold's weight", fa["wc1"] == fb["wc1"])
check("measured-target CV: held-out household's target does change its own test score",
      fa["test_learned_mse"] != fb["test_learned_mse"])
cv_pm = cross_validate_prosumer_weights(prosumer_records, target_keys=("rise_per_household_pu", "sag_per_household_pu"))
check("measured-target prosumer CV: one fold per bus", cv_pm["n_folds"] == 4)


# ---------------------------------------------------------------------------
# 7. Power-flow voltage impact physics (CIGRE MV)
# ---------------------------------------------------------------------------
print("\n=== 7. Power-flow voltage impact ===")
import warnings
import pandas as pd
from src.grid_voltage_impact import build_feeder_with_injections, self_induced_voltage_change, daily_voltage_impact

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    net, idx = build_feeder_with_injections([3, 11])
    dv_exp = self_induced_voltage_change(net, idx, {3: 0.0, 11: 0.2})
    dv_imp = self_induced_voltage_change(net, idx, {3: 0.0, 11: -0.2})
    dv_big = self_induced_voltage_change(net, idx, {3: 0.0, 11: 0.4})
    dv_zero = self_induced_voltage_change(net, idx, {3: 0.0, 11: 0.0})
check("exporting raises the bus's own voltage", dv_exp[11] > 0)
check("importing lowers the bus's own voltage", dv_imp[11] < 0)
check("doubling the export roughly doubles the rise (near-linear, justifying the per-household division)",
      1.8 < dv_big[11] / dv_exp[11] < 2.2, f"ratio {dv_big[11] / dv_exp[11]:.3f}")
check("a bus with zero injection has zero self-induced change", abs(dv_zero[3]) < 1e-12 and abs(dv_exp[3]) < 1e-12)
check("the network is restored after each call (the injection is still applied afterwards)",
      net.load.at[idx[11], "p_mw"] == -0.0)
expect_value_error("a bus missing from the CIGRE network is rejected", lambda: build_feeder_with_injections([99]))

ts = pd.to_datetime(["2017-03-19 10:00", "2017-03-19 20:00", "2017-03-20 10:00"])
per_interval = pd.DataFrame({"timestamp": ts, "bus": [3, 3, 3], "dv_pu": [0.004, -0.006, -0.001]})
dvi = daily_voltage_impact(per_interval, {3: 200})
d1 = dvi[dvi["date"] == ts[0].date()].iloc[0]
d2 = dvi[dvi["date"] == ts[2].date()].iloc[0]
check("daily rise is the day's largest positive change", np.isclose(d1["max_rise_pu"], 0.004))
check("daily sag is the day's largest negative change, as a magnitude", np.isclose(d1["max_sag_pu"], 0.006))
check("a day with no export has zero rise", d2["max_rise_pu"] == 0.0)
check("per-household values divide by the bus's house count",
      np.isclose(d1["rise_per_household_pu"], 0.004 / 200) and np.isclose(d1["sag_per_household_pu"], 0.006 / 200))
expect_value_error("a bus with no house count is rejected", lambda: daily_voltage_impact(per_interval, {}))

print(f"\n{_checks_run} checks run, all passed.")
