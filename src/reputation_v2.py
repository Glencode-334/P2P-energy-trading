"""
Improved reputation algorithm (Phase 1b): addresses three issues measured
directly in the base-model replication (see README.md "Findings"):

  1. The momentum term `1/((Mk-Mk,avg)/Mk,avg)` is unbounded and blew up to
     +-190 in simulation. Replaced with a bounded, monotonic squashing
     function of the same deviation.
  2. Reputation isn't bounded to [0,1] before being fed into threshold-based
     pricing (Eq. 5/10), which implicitly assumes a probability-like input.
     Fixed by squashing *every* raw indicator to [0,1] before combining:
     since weights sum to 1, the weighted score is then automatically in
     [0,1] (convex combination), and the moving average of two values in
     [0,1] stays in [0,1] -- no post-hoc clipping needed anywhere.
  3. Weights (wc1/wc2, wp1/wp2) are learned (src/weight_optimizer.py)
     instead of fixed at an arbitrary 0.5/0.5.

Calibration: each squashed indicator is centered so "benchmark / average"
behavior maps to 0.5, better-than-benchmark approaches 1, worse-than-
benchmark approaches 0 -- matching the base paper's own initial-reputation
seed of 0.5 (Section IV-A).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def squash(x: float, k: float = 1.0) -> float:
    """Logistic squashing centered at 0: squash(0)=0.5, bounded in (0,1).
    `k` controls sensitivity (steepness) around the center."""
    return 1.0 / (1.0 + math.exp(-k * x))


# ---------------------------------------------------------------------------
# Consumer side
# ---------------------------------------------------------------------------

@dataclass
class ConsumerParamsV2:
    wc1: float = 0.5
    wc2: float = 0.5
    alpha: float = 0.5
    beta: float = 0.5
    threshold: float = 0.95
    k_current: float = 0.15   # squashing sensitivity for the peak-current term
    k_consumption: float = 3.0  # squashing sensitivity for the consumption-deviation term
    ip_ref: float = 8.3       # reference peak current (A) where the term is neutral (0.5) -- population mean


def consumer_indicators(peak_current_A: float, daily_energy_kWh: float, benchmark_kWh: float,
                         params: ConsumerParamsV2) -> tuple[float, float]:
    """Return the two bounded (0,1) indicators used in the consumer score.
    term_current: 1 when Ip << ip_ref, 0.5 at Ip == ip_ref, ->0 as Ip grows.
    term_consumption: 1 when far under benchmark, 0.5 at benchmark, ->0 over.
    """
    current_dev = (params.ip_ref - peak_current_A) / params.ip_ref
    term_current = squash(current_dev, k=params.k_current)

    consumption_dev = (benchmark_kWh - daily_energy_kWh) / benchmark_kWh
    term_consumption = squash(consumption_dev, k=params.k_consumption)

    return term_current, term_consumption


def consumer_score_v2(peak_current_A: float, daily_energy_kWh: float, benchmark_kWh: float,
                       params: ConsumerParamsV2) -> float:
    """Bounded replacement for Eq. 3. Always in [0, 1]."""
    term_current, term_consumption = consumer_indicators(peak_current_A, daily_energy_kWh, benchmark_kWh, params)
    return params.wc1 * term_current + params.wc2 * term_consumption


def consumer_reputation_update_v2(peak_current_A: float, daily_energy_kWh: float, benchmark_kWh: float,
                                   previous_reputation: float, params: ConsumerParamsV2) -> tuple[float, float]:
    s_c = consumer_score_v2(peak_current_A, daily_energy_kWh, benchmark_kWh, params)
    r_c = params.alpha * s_c + params.beta * previous_reputation
    return s_c, r_c  # r_c in [0,1] by construction -- no normalization step needed


# ---------------------------------------------------------------------------
# Prosumer side
# ---------------------------------------------------------------------------

@dataclass
class ProsumerParamsV2:
    wp1: float = 0.5
    wp2: float = 0.5
    alpha: float = 0.5
    beta: float = 0.5
    threshold: float = 0.95
    k_momentum: float = 2.0     # squashing sensitivity for the momentum-deviation term
    k_export: float = 0.3       # squashing sensitivity for the export/import term


def prosumer_indicators(m_k: float, m_k_avg: float, exported_energy: float, imported_energy: float,
                         params: ProsumerParamsV2) -> tuple[float, float]:
    """
    term_momentum: 1 when Mk << Mk_avg (low voltage-rise contribution, good),
                   0.5 when Mk == Mk_avg, ->0 as Mk grows past the average.
                   This is the bounded replacement for the unstable
                   1/((Mk-Mk,avg)/Mk,avg) reciprocal.
    term_export:   1 when EE >> EI (strong net exporter), 0.5 when EE == EI
                   (self-sufficient), ->0 as import dominates export.
    """
    deviation = (m_k - m_k_avg) / m_k_avg if m_k_avg != 0 else 0.0
    term_momentum = squash(-deviation, k=params.k_momentum)

    export_ratio = (exported_energy - imported_energy) / imported_energy if imported_energy != 0 else 0.0
    term_export = squash(export_ratio, k=params.k_export)

    return term_momentum, term_export


def prosumer_score_v2(m_k: float, m_k_avg: float, exported_energy: float, imported_energy: float,
                       params: ProsumerParamsV2) -> float:
    """Bounded replacement for Eq. 8. Always in [0, 1]."""
    term_momentum, term_export = prosumer_indicators(m_k, m_k_avg, exported_energy, imported_energy, params)
    return params.wp1 * term_momentum + params.wp2 * term_export


def prosumer_reputation_update_v2(m_k: float, m_k_avg: float, exported_energy: float, imported_energy: float,
                                   previous_reputation: float, params: ProsumerParamsV2) -> tuple[float, float]:
    s_p = prosumer_score_v2(m_k, m_k_avg, exported_energy, imported_energy, params)
    r_p = params.alpha * s_p + params.beta * previous_reputation
    return s_p, r_p  # r_p in [0,1] by construction


# ---------------------------------------------------------------------------
# Pricing (Eq. 5 / 10 unchanged in form, but now receive well-behaved [0,1] input)
# ---------------------------------------------------------------------------

def consumer_price_v2(energy_price: float, reputation: float, threshold: float = 0.95) -> float:
    if reputation >= threshold:
        return energy_price * (1 - (reputation - threshold))
    return energy_price + energy_price * (threshold - reputation)


def prosumer_price_v2(energy_price: float, reputation: float, threshold: float = 0.95) -> float:
    if reputation <= threshold:
        return energy_price * (0.5 + reputation)
    return energy_price
