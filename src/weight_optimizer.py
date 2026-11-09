"""
Learn wc1/wc2 and wp1/wp2 against an independent grid-stability objective,
instead of using the base paper's arbitrary 0.5/0.5 split.

Design (see discussion in README / conversation): the optimization target is
built from a *different* functional form than the score itself (a squared
capacity-violation penalty past a fixed safe threshold, rather than the
smooth deviation-from-benchmark used in consumer_score_v2 /
prosumer_score_v2) -- otherwise "optimizing against grid stress" would be
circular, since the raw score terms are themselves stress proxies.

Because wc1+wc2=1 and wp1+wp2=1, this is a 1-D search in each case: a fine
grid search over wc1 in [0,1] (and separately wp1) is sufficient, exact, and
trivially reproducible -- no gradient machinery needed.
"""

from __future__ import annotations

import numpy as np

from src.reputation_v2 import ConsumerParamsV2, ProsumerParamsV2, consumer_score_v2, prosumer_score_v2
from src.network_position import ConsumerParamsNetwork, consumer_score_network


def consumer_stress_components(peak_current_A: float, daily_energy_kWh: float,
                                ip_safe: float, energy_safe: float) -> tuple[float, float]:
    """Independent grid-stress proxies (squared violation beyond a fixed safe
    threshold -- NOT the same shape as the score's smooth deviation terms),
    one per raw factor so the optimizer has a genuine two-factor trade-off
    instead of collapsing onto whichever single factor the target happens to
    be built from."""
    overcurrent = max(0.0, peak_current_A - ip_safe) ** 2
    overconsumption = max(0.0, daily_energy_kWh - energy_safe) ** 2
    return overcurrent, overconsumption


def prosumer_stress_components(m_k: float, mk_safe: float, exported_energy: float,
                                imported_energy: float, import_deficit_safe: float) -> tuple[float, float]:
    """Two independent stress proxies: momentum beyond a safe threshold, and
    import-reliance (EI - EE) beyond a safe margin."""
    overmomentum = max(0.0, m_k - mk_safe) ** 2
    overdeficit = max(0.0, (imported_energy - exported_energy) - import_deficit_safe) ** 2
    return overmomentum, overdeficit


def trade_harm_index(accuracy: float, timeliness: float, cancellation_rate: float, dispute_rate: float) -> float:
    """
    Independent 'buyer harm' proxy for trade-reliability weight learning --
    deliberately a different functional form (squared penalties, different
    relative emphasis) than the linear weighted-sum score in
    trade_reliability.py, so optimizing against it isn't circular.
    Cancellations and disputes are confirmed bad outcomes (weight 2x);
    accuracy/timeliness shortfalls are degrees of quality (weight 1x).
    """
    return ((1 - accuracy) ** 2 + (1 - timeliness) ** 2
            + 2 * cancellation_rate ** 2 + 2 * dispute_rate ** 2)


def optimize_trade_weights(records: list[dict], n_samples: int = 5000, seed: int = 3) -> dict:
    """
    records: list of {"accuracy", "timeliness", "cancellation_rate",
    "dispute_rate"} per seller-window. Searches the weight simplex
    (w_accuracy + w_timeliness + w_cancellation + w_dispute = 1) via random
    Dirichlet sampling -- simple, exact enough at this sample count, and
    avoids pulling in a constrained optimizer dependency for a 3-DoF search.
    """
    rng = np.random.default_rng(seed)
    target, _ = trade_target(records)

    acc = np.array([r["accuracy"] for r in records])
    tim = np.array([r["timeliness"] for r in records])
    can = np.array([r["cancellation_rate"] for r in records])
    dis = np.array([r["dispute_rate"] for r in records])

    candidates = rng.dirichlet(alpha=[1, 1, 1, 1], size=n_samples)  # each row sums to 1
    # always test the base paper's implicit equal-weight baseline too
    candidates = np.vstack([candidates, [0.25, 0.25, 0.25, 0.25]])

    scores = (candidates[:, 0:1] * acc + candidates[:, 1:2] * tim
              + candidates[:, 2:3] * (1 - can) + candidates[:, 3:4] * (1 - dis))
    losses = np.mean((scores - target[None, :]) ** 2, axis=1)

    best_idx = int(np.argmin(losses))
    baseline_idx = len(candidates) - 1
    w = candidates[best_idx]
    return {
        "w_accuracy": float(w[0]), "w_timeliness": float(w[1]),
        "w_cancellation": float(w[2]), "w_dispute": float(w[3]),
        "loss": float(losses[best_idx]), "baseline_loss": float(losses[baseline_idx]),
    }


def _fit_minmax(values: np.ndarray) -> tuple[float, float]:
    return float(values.min()), float(values.max())


def _apply_minmax(values: np.ndarray, scale: tuple[float, float]) -> np.ndarray:
    """Min-max scale with a (lo, hi) fitted elsewhere. On the data the scale
    was fitted on this is plain min-max normalization; on held-out data,
    values outside the fitted range are clipped to [0, 1]."""
    lo, hi = scale
    if hi > lo:
        return np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return np.zeros_like(values, dtype=float)


# ---------------------------------------------------------------------------
# Target construction, split out of the optimizers so a held-out fold can be
# scored against thresholds and min-max scales fitted on the training fold
# only (see cross_validate_* below). Passing scale=None fits it on `records`.
# ---------------------------------------------------------------------------

def consumer_target(records: list[dict], ip_safe: float, energy_safe: float,
                    scale: tuple | None = None) -> tuple[np.ndarray, tuple]:
    overcurrent, overconsumption = (np.array(c) for c in zip(*[
        consumer_stress_components(r["peak_current_A"], r["daily_energy_kWh"], ip_safe, energy_safe)
        for r in records
    ]))
    if scale is None:
        scale = (_fit_minmax(overcurrent), _fit_minmax(overconsumption))
    # Each stress component normalized independently before combining, so
    # neither factor dominates purely because of its raw units/scale.
    combined_stress = 0.5 * _apply_minmax(overcurrent, scale[0]) + 0.5 * _apply_minmax(overconsumption, scale[1])
    return 1 - combined_stress, scale  # high stress -> low desired reputation


def prosumer_target(records: list[dict], mk_safe: float, import_deficit_safe: float,
                    scale: tuple | None = None) -> tuple[np.ndarray, tuple]:
    overmomentum, overdeficit = (np.array(c) for c in zip(*[
        prosumer_stress_components(r["m_k"], mk_safe, r["EE"], r["EI"], import_deficit_safe)
        for r in records
    ]))
    if scale is None:
        scale = (_fit_minmax(overmomentum), _fit_minmax(overdeficit))
    combined_stress = 0.5 * _apply_minmax(overmomentum, scale[0]) + 0.5 * _apply_minmax(overdeficit, scale[1])
    return 1 - combined_stress, scale


def trade_target(records: list[dict], scale: tuple | None = None) -> tuple[np.ndarray, tuple]:
    harm = np.array([trade_harm_index(r["accuracy"], r["timeliness"], r["cancellation_rate"], r["dispute_rate"])
                     for r in records])
    if scale is None:
        scale = _fit_minmax(harm)
    return 1 - _apply_minmax(harm, scale), scale


def measured_target(records: list[dict], keys: tuple[str, ...],
                    scale: tuple | None = None) -> tuple[np.ndarray, tuple]:
    """
    Target from physically measured (or power-flow-computed) stress values
    stored on each record under `keys` -- e.g. ("voltage_sag_V",) for
    consumers, ("rise_per_household_pu", "sag_per_household_pu") for
    prosumers. Unlike consumer_target/prosumer_target, nothing here is
    computed from the score's own inputs. Each key is min-max scaled
    separately and the components averaged with equal weight (the same
    combination rule as the proxy targets); higher stress -> lower target.
    """
    comps = [np.array([r[k] for r in records], dtype=float) for k in keys]
    if any(np.isnan(c).any() for c in comps):
        raise ValueError(f"missing values in measured target keys {keys}")
    if scale is None:
        scale = tuple(_fit_minmax(c) for c in comps)
    stress = np.mean([_apply_minmax(c, s) for c, s in zip(comps, scale)], axis=0)
    return 1 - stress, scale


def _fit_1d(score_fn, target: np.ndarray, w_grid: np.ndarray | None = None) -> tuple[float, float, float, np.ndarray]:
    """Grid search of w1 (w2 = 1 - w1); same grid and baseline rule as optimize_consumer_weights."""
    if w_grid is None:
        w_grid = np.linspace(0, 1, 101)
    losses = np.array([np.mean((score_fn(w) - target) ** 2) for w in w_grid])
    best = int(np.argmin(losses))
    return float(w_grid[best]), float(losses[best]), float(losses[np.argmin(np.abs(w_grid - 0.5))]), losses


def fit_consumer_weights_measured(records: list[dict], benchmark_kWh: float, keys: tuple[str, ...],
                                  k_current: float = 0.15, k_consumption: float = 3.0) -> dict:
    """Same contract as optimize_consumer_weights (bootstrap_pipeline-compatible), measured target."""
    target, _ = measured_target(records, keys)
    w, loss, base, _ = _fit_1d(lambda w1: consumer_scores(records, w1, benchmark_kWh, k_current, k_consumption), target)
    return {"wc1": w, "wc2": 1 - w, "loss": loss, "baseline_loss": base}


def fit_prosumer_weights_measured(records: list[dict], keys: tuple[str, ...],
                                  k_momentum: float = 2.0, k_export: float = 0.3) -> dict:
    """Same contract as optimize_prosumer_weights (bootstrap_pipeline-compatible), measured target."""
    target, _ = measured_target(records, keys)
    w, loss, base, _ = _fit_1d(lambda w1: prosumer_scores(records, w1, k_momentum, k_export), target)
    return {"wp1": w, "wp2": 1 - w, "loss": loss, "baseline_loss": base}


def consumer_scores(records: list[dict], wc1: float, benchmark_kWh: float,
                    k_current: float = 0.15, k_consumption: float = 3.0) -> np.ndarray:
    params = ConsumerParamsV2(wc1=wc1, wc2=1 - wc1, k_current=k_current, k_consumption=k_consumption)
    return np.array([consumer_score_v2(r["peak_current_A"], r["daily_energy_kWh"], benchmark_kWh, params)
                     for r in records])


def prosumer_scores(records: list[dict], wp1: float, k_momentum: float = 2.0, k_export: float = 0.3) -> np.ndarray:
    params = ProsumerParamsV2(wp1=wp1, wp2=1 - wp1, k_momentum=k_momentum, k_export=k_export)
    return np.array([prosumer_score_v2(r["m_k"], r["m_k_avg"], r["EE"], r["EI"], params) for r in records])


def trade_scores(records: list[dict], weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return (w[0] * np.array([r["accuracy"] for r in records])
            + w[1] * np.array([r["timeliness"] for r in records])
            + w[2] * (1 - np.array([r["cancellation_rate"] for r in records]))
            + w[3] * (1 - np.array([r["dispute_rate"] for r in records])))


# ---------------------------------------------------------------------------
# Held-out evaluation. The optimize_* functions above report MSE on the same
# records the weights (and the target's thresholds/scales) were fit on. These
# functions instead run leave-one-group-out cross-validation: for each group
# (a household, a bus, a day), every data-derived quantity -- safety
# thresholds, target min-max scales, and the weights themselves -- is fit on
# the remaining groups only, then the held-out group is scored. Out-of-fold
# squared errors are pooled over all records, so each record is scored
# exactly once, by a model that never saw it.
# ---------------------------------------------------------------------------

def _summarize_folds(folds: list[dict], sq_learned: list, sq_baseline: list, weight_key: str) -> dict:
    sq_learned = np.concatenate(sq_learned)
    sq_baseline = np.concatenate(sq_baseline)
    learned_mse = float(sq_learned.mean())
    baseline_mse = float(sq_baseline.mean())
    return {
        "n_records": int(sq_learned.size), "n_folds": len(folds),
        "heldout_learned_mse": learned_mse, "heldout_baseline_mse": baseline_mse,
        "heldout_reduction_pct": 100 * (1 - learned_mse / baseline_mse) if baseline_mse > 0 else 0.0,
        "folds_learned_better": sum(f["test_learned_mse"] < f["test_baseline_mse"] for f in folds),
        "folds_tied": sum(np.isclose(f["test_learned_mse"], f["test_baseline_mse"]) for f in folds),
        "weight_range_across_folds": [min(f[weight_key] for f in folds), max(f[weight_key] for f in folds)]
                                     if weight_key else None,
        "folds": folds,
    }


def _logo_splits(records: list[dict], group_key: str):
    groups = sorted({r[group_key] for r in records}, key=str)
    if len(groups) < 2:
        raise ValueError(f"need at least 2 distinct '{group_key}' groups for leave-one-group-out, got {len(groups)}")
    for g in groups:
        train = [r for r in records if r[group_key] != g]
        test = [r for r in records if r[group_key] == g]
        yield g, train, test


def cross_validate_consumer_weights(records: list[dict], benchmark_kWh: float, group_key: str = "home_id",
                                     k_current: float = 0.15, k_consumption: float = 3.0,
                                     target_keys: tuple[str, ...] | None = None) -> dict:
    """target_keys=None: the original stress proxy. Otherwise the measured
    target built from those record keys (see measured_target)."""
    folds, sq_l, sq_b = [], [], []
    for g, train, test in _logo_splits(records, group_key):
        if target_keys is None:
            # same threshold rules as experiments/improved_experiment.py, but on the training fold only
            ips = np.array([r["peak_current_A"] for r in train])
            energies = np.array([r["daily_energy_kWh"] for r in train])
            ip_safe = float(ips.mean() + ips.std())
            energy_safe = float(energies.mean() + energies.std())
            fit = optimize_consumer_weights(train, benchmark_kWh, ip_safe, energy_safe, k_current, k_consumption)
            _, scale = consumer_target(train, ip_safe, energy_safe)
            y, _ = consumer_target(test, ip_safe, energy_safe, scale)
        else:
            fit = fit_consumer_weights_measured(train, benchmark_kWh, target_keys, k_current, k_consumption)
            _, scale = measured_target(train, target_keys)
            y, _ = measured_target(test, target_keys, scale)
        e_l = (consumer_scores(test, fit["wc1"], benchmark_kWh, k_current, k_consumption) - y) ** 2
        e_b = (consumer_scores(test, 0.5, benchmark_kWh, k_current, k_consumption) - y) ** 2
        sq_l.append(e_l)
        sq_b.append(e_b)
        folds.append({"held_out": g, "n_test": len(test), "wc1": fit["wc1"], "train_learned_mse": fit["loss"],
                      "test_learned_mse": float(e_l.mean()), "test_baseline_mse": float(e_b.mean())})
    return _summarize_folds(folds, sq_l, sq_b, "wc1")


def cross_validate_prosumer_weights(records: list[dict], group_key: str = "bus",
                                     k_momentum: float = 2.0, k_export: float = 0.3,
                                     target_keys: tuple[str, ...] | None = None) -> dict:
    """target_keys=None: the original stress proxy. Otherwise the measured
    target built from those record keys (see measured_target)."""
    folds, sq_l, sq_b = [], [], []
    for g, train, test in _logo_splits(records, group_key):
        if target_keys is None:
            mks = np.array([r["m_k"] for r in train])
            deficits = np.array([r["EI"] - r["EE"] for r in train])
            mk_safe = float(mks.mean() + mks.std())
            import_deficit_safe = float(deficits.mean())
            fit = optimize_prosumer_weights(train, mk_safe, import_deficit_safe, k_momentum, k_export)
            _, scale = prosumer_target(train, mk_safe, import_deficit_safe)
            y, _ = prosumer_target(test, mk_safe, import_deficit_safe, scale)
        else:
            fit = fit_prosumer_weights_measured(train, target_keys, k_momentum, k_export)
            _, scale = measured_target(train, target_keys)
            y, _ = measured_target(test, target_keys, scale)
        e_l = (prosumer_scores(test, fit["wp1"], k_momentum, k_export) - y) ** 2
        e_b = (prosumer_scores(test, 0.5, k_momentum, k_export) - y) ** 2
        sq_l.append(e_l)
        sq_b.append(e_b)
        folds.append({"held_out": g, "n_test": len(test), "wp1": fit["wp1"], "train_learned_mse": fit["loss"],
                      "test_learned_mse": float(e_l.mean()), "test_baseline_mse": float(e_b.mean())})
    return _summarize_folds(folds, sq_l, sq_b, "wp1")


def cross_validate_trade_weights(records: list[dict], group_key: str = "day",
                                  n_samples: int = 5000, seed: int = 3) -> dict:
    folds, sq_l, sq_b = [], [], []
    for g, train, test in _logo_splits(records, group_key):
        fit = optimize_trade_weights(train, n_samples=n_samples, seed=seed)
        w = [fit["w_accuracy"], fit["w_timeliness"], fit["w_cancellation"], fit["w_dispute"]]
        _, scale = trade_target(train)
        y, _ = trade_target(test, scale)
        e_l = (trade_scores(test, w) - y) ** 2
        e_b = (trade_scores(test, [0.25] * 4) - y) ** 2
        sq_l.append(e_l)
        sq_b.append(e_b)
        folds.append({"held_out": g, "n_test": len(test), "weights": w, "train_learned_mse": fit["loss"],
                      "test_learned_mse": float(e_l.mean()), "test_baseline_mse": float(e_b.mean())})
    return _summarize_folds(folds, sq_l, sq_b, None)


def optimize_consumer_weights(records: list[dict], benchmark_kWh: float, ip_safe: float,
                               energy_safe: float | None = None,
                               k_current: float = 0.15, k_consumption: float = 3.0,
                               w_grid: np.ndarray | None = None) -> dict:
    """
    records: list of {"peak_current_A": ..., "daily_energy_kWh": ...} pooled
    across all real consumer-days.
    Returns the wc1 (wc2=1-wc1) that best makes the raw score track the
    independent stress-based target, plus the loss curve for reporting.
    """
    if w_grid is None:
        w_grid = np.linspace(0, 1, 101)
    if energy_safe is None:
        energies = np.array([r["daily_energy_kWh"] for r in records])
        energy_safe = float(energies.mean() + energies.std())

    target, _ = consumer_target(records, ip_safe, energy_safe)

    losses = []
    for wc1 in w_grid:
        scores = consumer_scores(records, wc1, benchmark_kWh, k_current, k_consumption)
        losses.append(np.mean((scores - target) ** 2))

    losses = np.array(losses)
    best_idx = int(np.argmin(losses))
    return {
        "wc1": float(w_grid[best_idx]), "wc2": float(1 - w_grid[best_idx]),
        "loss": float(losses[best_idx]),
        "baseline_loss": float(losses[np.argmin(np.abs(w_grid - 0.5))]),
        "w_grid": w_grid, "losses": losses,
    }


def optimize_prosumer_weights(records: list[dict], mk_safe: float,
                               import_deficit_safe: float | None = None,
                               k_momentum: float = 2.0, k_export: float = 0.3,
                               w_grid: np.ndarray | None = None) -> dict:
    """
    records: list of {"m_k", "m_k_avg", "EE", "EI"} pooled across all real
    prosumer bus-days.
    """
    if w_grid is None:
        w_grid = np.linspace(0, 1, 101)
    if import_deficit_safe is None:
        deficits = np.array([r["EI"] - r["EE"] for r in records])
        import_deficit_safe = float(deficits.mean())

    target, _ = prosumer_target(records, mk_safe, import_deficit_safe)

    losses = []
    for wp1 in w_grid:
        scores = prosumer_scores(records, wp1, k_momentum, k_export)
        losses.append(np.mean((scores - target) ** 2))

    losses = np.array(losses)
    best_idx = int(np.argmin(losses))
    return {
        "wp1": float(w_grid[best_idx]), "wp2": float(1 - w_grid[best_idx]),
        "loss": float(losses[best_idx]),
        "baseline_loss": float(losses[np.argmin(np.abs(w_grid - 0.5))]),
        "w_grid": w_grid, "losses": losses,
    }


# ---------------------------------------------------------------------------
# Network-position consumer score (src/network_position.py): own voltage drop
# Z x I_peak in place of raw peak current. Records need "z_ohm" (estimated
# from a calibration period disjoint from the scored days) as well as the
# usual consumer fields. drop_ref -- the neutral point of the drop term -- is
# data-derived, so it is fit on training records only, like every other
# threshold in this module.
# ---------------------------------------------------------------------------

def network_scores(records: list[dict], w_drop: float, benchmark_kWh: float, drop_ref: float) -> np.ndarray:
    params = ConsumerParamsNetwork(w_drop=w_drop, w_consumption=1 - w_drop, drop_ref=drop_ref)
    return np.array([consumer_score_network(r["peak_current_A"], r["daily_energy_kWh"], r["z_ohm"],
                                            benchmark_kWh, params) for r in records])


def fit_drop_ref(records: list[dict]) -> float:
    """Population-mean own drop, mirroring reputation_v2's ip_ref (population-mean peak current)."""
    return float(np.mean([r["z_ohm"] * r["peak_current_A"] for r in records]))


def fit_network_weights_measured(records: list[dict], benchmark_kWh: float, keys: tuple[str, ...]) -> dict:
    """Same contract as optimize_consumer_weights (bootstrap_pipeline-compatible)."""
    drop_ref = fit_drop_ref(records)
    target, _ = measured_target(records, keys)
    w, loss, base, _ = _fit_1d(lambda w1: network_scores(records, w1, benchmark_kWh, drop_ref), target)
    return {"w_drop": w, "w_consumption": 1 - w, "loss": loss, "baseline_loss": base}


def cross_validate_network_weights(records: list[dict], benchmark_kWh: float, keys: tuple[str, ...],
                                   group_key: str = "home_id") -> dict:
    """Leave-one-group-out, as cross_validate_consumer_weights: drop_ref, the
    target scaling and w_drop are all fit on the training households; the
    held-out household is scored with its own z_ohm, which its own meter
    estimated from its own calibration days."""
    folds, sq_l, sq_b = [], [], []
    for g, train, test in _logo_splits(records, group_key):
        fit = fit_network_weights_measured(train, benchmark_kWh, keys)
        drop_ref = fit_drop_ref(train)
        _, scale = measured_target(train, keys)
        y, _ = measured_target(test, keys, scale)
        e_l = (network_scores(test, fit["w_drop"], benchmark_kWh, drop_ref) - y) ** 2
        e_b = (network_scores(test, 0.5, benchmark_kWh, drop_ref) - y) ** 2
        sq_l.append(e_l)
        sq_b.append(e_b)
        folds.append({"held_out": g, "n_test": len(test), "w_drop": fit["w_drop"], "drop_ref": drop_ref,
                      "train_learned_mse": fit["loss"],
                      "test_learned_mse": float(e_l.mean()), "test_baseline_mse": float(e_b.mean())})
    return _summarize_folds(folds, sq_l, sq_b, "w_drop")
