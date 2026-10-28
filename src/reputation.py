"""
Core multi-parameter reputation algorithm from the base paper.

Equation numbers in docstrings refer to:
  Yapa et al., "Empowering P2P Energy Networks: A Blockchain-Based
  Multi-Parameter Reputation Management System for Grid Enhancement",
  IEEE Open Access Journal of Power and Energy, Vol. 12, 2025.
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Generic weighted-metric + moving-average core (Eq. 1, Eq. 2)
# ---------------------------------------------------------------------------

def weighted_score(values: list[float], weights: list[float]) -> float:
    """Eq. 1: S_j = sum_i w_i * X_i, with sum(w_i) = 1."""
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1, got {sum(weights)}")
    return sum(w * x for w, x in zip(weights, values))


def moving_average_reputation(current_score: float, previous_reputation: float,
                               alpha: float = 0.5, beta: float = 0.5) -> float:
    """Eq. 2 / 4 / 9: R_t = alpha * S + beta * R_{t-1}, with alpha + beta = 1."""
    if abs(alpha + beta - 1.0) > 1e-6:
        raise ValueError(f"alpha + beta must equal 1, got {alpha + beta}")
    return alpha * current_score + beta * previous_reputation


# ---------------------------------------------------------------------------
# Consumer reputation (Eq. 3, 4, 5)
# ---------------------------------------------------------------------------

@dataclass
class ConsumerParams:
    wc1: float = 0.5          # weight on inverse peak current
    wc2: float = 0.5          # weight on consumption-deviation term
    alpha: float = 0.5        # moving-average weight on current score
    beta: float = 0.5         # moving-average weight on previous reputation
    threshold: float = 0.95   # decision threshold (95%)


def consumer_score(peak_current_A: float, daily_energy_kWh: float, benchmark_kWh: float,
                    params: ConsumerParams) -> float:
    """
    Eq. 3: S_c = wc1 * (1/Ip) + wc2 * (Ed - Ea)/Ed

    Ip  = peak current (A), averaged over a day
    Ed  = benchmark daily consumption (kWh)
    Ea  = actual daily consumption (kWh)

    A consumer who draws little peak current and consumes close to (or
    below) the benchmark gets a high score.
    """
    if peak_current_A <= 0:
        raise ValueError("peak_current_A must be > 0")
    term_current = 1.0 / peak_current_A
    term_consumption = (benchmark_kWh - daily_energy_kWh) / benchmark_kWh
    return params.wc1 * term_current + params.wc2 * term_consumption


def consumer_reputation_update(peak_current_A: float, daily_energy_kWh: float, benchmark_kWh: float,
                                previous_reputation: float, params: ConsumerParams) -> tuple[float, float]:
    """Returns (raw_score S_c, updated reputation R_c,t) per Eq. 3-4."""
    s_c = consumer_score(peak_current_A, daily_energy_kWh, benchmark_kWh, params)
    r_c = moving_average_reputation(s_c, previous_reputation, params.alpha, params.beta)
    return s_c, r_c


def consumer_price(energy_price: float, reputation_normalized: float, params: ConsumerParams) -> float:
    """
    Eq. 5: threshold-based discount/surcharge on the electricity purchase price.
        Rc >= 95%  -> EP * (1 - (Rc - 0.95))          [discount]
        Rc <  95%  -> EP + EP * (0.95 - Rc)           [surcharge]
    `reputation_normalized` is Rc divided by the max achievable score for the
    session (i.e. already in [0, 1]).
    """
    rc = reputation_normalized
    if rc >= params.threshold:
        return energy_price * (1 - (rc - params.threshold))
    return energy_price + energy_price * (params.threshold - rc)


# ---------------------------------------------------------------------------
# Prosumer reputation (Eq. 6, 7, 8, 9, 10)
# ---------------------------------------------------------------------------

@dataclass
class ProsumerParams:
    wp1: float = 0.5          # weight on momentum-deviation term
    wp2: float = 0.5          # weight on export/import ratio term
    alpha: float = 0.5
    beta: float = 0.5
    threshold: float = 0.95


def momentum(exported_energy: float, distance: float) -> float:
    """Eq. 6: M_k = E_E * d  (voltage-rise proxy for a single PV installation)."""
    return exported_energy * distance


def normalized_momentum(m_k: float, all_momenta: list[float]) -> float:
    """Eq. 7: M_T,k = M_k / sum(M_1..M_N) over all N installations in the network."""
    total = sum(all_momenta)
    if total == 0:
        return 0.0
    return m_k / total


def prosumer_score(m_k: float, m_k_avg: float, exported_energy: float, imported_energy: float,
                    params: ProsumerParams) -> float:
    """
    Eq. 8: S_p = wp1 * (1 / ((M_k - M_k,avg) / M_k,avg)) + wp2 * (E_E - E_I)/E_I

    A prosumer whose momentum (voltage-rise contribution) sits close to the
    network average, and who is close to self-sufficient (export ~ import)
    rather than wildly over-exporting, gets a high score.
    """
    if imported_energy <= 0:
        raise ValueError("imported_energy must be > 0")
    deviation = (m_k - m_k_avg) / m_k_avg if m_k_avg != 0 else 0.0
    if deviation == 0:
        term_momentum = 0.0  # no deviation from the average -> no penalty/bonus from this term
    else:
        term_momentum = 1.0 / deviation
    term_export = (exported_energy - imported_energy) / imported_energy
    return params.wp1 * term_momentum + params.wp2 * term_export


def prosumer_reputation_update(m_k: float, m_k_avg: float, exported_energy: float, imported_energy: float,
                                previous_reputation: float, params: ProsumerParams) -> tuple[float, float]:
    """Returns (raw_score S_p, updated reputation R_p,t) per Eq. 8-9."""
    s_p = prosumer_score(m_k, m_k_avg, exported_energy, imported_energy, params)
    r_p = moving_average_reputation(s_p, previous_reputation, params.alpha, params.beta)
    return s_p, r_p


def prosumer_price(energy_price: float, reputation_normalized: float, params: ProsumerParams) -> float:
    """
    Eq. 10: threshold-based bonus/restriction on the electricity selling price.
        Rp <= 95%  -> EP * (0.5 + Rp)
        Rp >  95%  -> EP
    """
    rp = reputation_normalized
    if rp <= params.threshold:
        return energy_price * (0.5 + rp)
    return energy_price


# ---------------------------------------------------------------------------
# Normalization helper shared by both sides
# ---------------------------------------------------------------------------

def normalize_reputation(reputation: float, max_reputation: float) -> float:
    """Divide the raw moving-average reputation by the max achievable score
    in the session, as described in Sections III-E-1/2."""
    if max_reputation == 0:
        return 0.0
    return reputation / max_reputation
