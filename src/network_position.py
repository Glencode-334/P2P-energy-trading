"""
Network-position term for the consumer reputation score, estimated by each
smart meter from its own data.

Motivation (paper Section VI-B): voltage stress at a connection point
depends on the impedance between that point and the transformer, which a
score built only from a participant's own current and energy cannot see. On
the 8 metered households, weighting the score on peak current ranks
household-days *within* a household correctly against measured voltage sag,
but ranks households against each other in the wrong order, because the
household with the worst sags (home 4) draws little current and sits at a
weak point of the network. The base paper's momentum term M_k = E_E x d
tries to include position for prosumers, but leaves the distance d
unspecified.

Estimate. A meter sees its own voltage respond to its own current. Between
two consecutive 5-minute intervals, a step in the household's own current
dI is met by a voltage change dV ~= -Z dI, where Z is the Thevenin
impedance seen from the connection point. Using first differences rather
than levels matters: in levels, the evening peak lowers everyone's voltage
while raising this household's current, so a level regression folds the
neighbours' effect into Z. Per phase, steps with |dI| >= min_step_A are
kept, and Z is the median of -dV/dI over all kept steps (robust to the
upstream voltage changes that coincide with some steps). Phases are pooled
because a three-phase home's appliance steps land on one phase at a time;
averaging currents across phases first would shrink every step by 3x.

Term. Z x I_peak is the voltage drop the household's own peak draw causes at
its connection point -- behaviour (I_peak) scaled by position (Z). It enters
the bounded score exactly like the peak-current term of reputation_v2: a
logistic squash of its relative deviation from a reference, so the
convexity argument for boundedness is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.reputation_v2 import squash

INTERVAL_S = 300  # GECAD loggers record 5-minute intervals


def voltage_steps(phase_vi: pd.DataFrame, interval_s: int = INTERVAL_S) -> pd.DataFrame:
    """Consecutive-interval differences per phase: columns timestamp, phase,
    dv, di. Only pairs exactly one interval apart are kept (a logging gap is
    not a step)."""
    out = []
    for p, g in phase_vi.sort_values("timestamp").groupby("phase"):
        dt = g["timestamp"].diff().dt.total_seconds()
        ok = dt == interval_s
        out.append(pd.DataFrame({"timestamp": g["timestamp"][ok], "phase": p,
                                 "dv": g["v"].diff()[ok], "di": g["i"].diff()[ok]}))
    return pd.concat(out, ignore_index=True)


def estimate_network_impedance(phase_vi: pd.DataFrame, min_step_A: float = 1.0,
                               min_steps: int = 10) -> dict:
    """Median of -dV/dI over current steps of at least min_step_A, pooled
    across phases. Raises ValueError if fewer than min_steps qualify."""
    st = voltage_steps(phase_vi)
    st = st[st["di"].abs() >= min_step_A]
    if len(st) < min_steps:
        raise ValueError(f"only {len(st)} current steps >= {min_step_A} A (need {min_steps})")
    return {"z_ohm": float(np.median(-st["dv"] / st["di"])), "n_steps": int(len(st))}


@dataclass
class ConsumerParamsNetwork:
    w_drop: float = 0.5           # weight on the own-voltage-drop term
    w_consumption: float = 0.5    # weight on the consumption-deviation term (as reputation_v2)
    drop_ref: float = 4.0         # reference own drop (V) where the term is neutral (0.5); fit on training data
    k_drop: float = 0.15          # same sensitivity as reputation_v2's k_current, for comparability
    k_consumption: float = 3.0    # as reputation_v2


def consumer_indicators_network(peak_current_A: float, daily_energy_kWh: float, z_ohm: float,
                                benchmark_kWh: float, params: ConsumerParamsNetwork) -> tuple[float, float]:
    """term_drop: 1 when the household's own peak voltage drop Z x I_peak is
    far below drop_ref, 0.5 at drop_ref, -> 0 above. term_consumption: as
    reputation_v2.consumer_indicators."""
    drop = z_ohm * peak_current_A
    term_drop = squash((params.drop_ref - drop) / params.drop_ref, k=params.k_drop)
    term_consumption = squash((benchmark_kWh - daily_energy_kWh) / benchmark_kWh, k=params.k_consumption)
    return term_drop, term_consumption


def consumer_score_network(peak_current_A: float, daily_energy_kWh: float, z_ohm: float,
                           benchmark_kWh: float, params: ConsumerParamsNetwork) -> float:
    if not np.isclose(params.w_drop + params.w_consumption, 1.0):
        raise ValueError("w_drop + w_consumption must equal 1 (convex combination keeps the score in [0,1])")
    t_drop, t_cons = consumer_indicators_network(peak_current_A, daily_energy_kWh, z_ohm, benchmark_kWh, params)
    return params.w_drop * t_drop + params.w_consumption * t_cons
