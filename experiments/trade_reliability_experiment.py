"""
Trade-reliability reputation layer: validation + real-data demo.

1) Learn the 4 trade weights (w_accuracy, w_timeliness, w_cancellation,
   w_dispute) from the real-grounded 5-bus/7-day hourly trade simulation,
   against an independent "buyer harm" proxy (src/weight_optimizer.py).
2) Validate those learned weights on a purely synthetic archetype test
   (reliable / flaky / strategic-canceller sellers) -- the real data alone
   can't demonstrate separation, since none of the 5 real buses are
   deliberately unreliable.
3) Run the real-grounded 5-bus demo itself, showing day-by-day trade
   reliability reputation alongside the existing grid-behavior reputation
   for the same buses (two separate, visible scores, per project decision).

Run from the project root: python experiments/trade_reliability_experiment.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_prosumer_network, build_house_complex_profiles
from src.trade_reliability import TradeWeights, window_reliability_score, trade_reputation_update
from src.trade_simulator import hourly_export_by_bus, real_grounded_trades, archetype_trades, ARCHETYPES, DAYLIGHT_HOURS
from src.weight_optimizer import optimize_trade_weights

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
HOUSE_BUSES = [3, 7, 8, 10, 11]
N_ARCHETYPE_DAYS = 30
MIN_TRADE_EVENTS = 10  # below this, a bus has too little real PV activity to evaluate trade reliability at all


def _daily_windows(events: list) -> dict[int, list]:
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e.day, []).append(e)
    return by_day


def gather_trade_records():
    """Pooled per-bus-per-day reliability-window records (post bus-filtering),
    reused by both weight learning and bootstrap significance testing."""
    net = load_prosumer_network()
    prof = build_house_complex_profiles(net)
    prof = prof[prof["bus"].isin(HOUSE_BUSES)]
    hourly = hourly_export_by_bus(prof)
    events_by_bus = real_grounded_trades(hourly)
    dropped = {b: len(ev) for b, ev in events_by_bus.items() if len(ev) < MIN_TRADE_EVENTS}
    events_by_bus = {b: ev for b, ev in events_by_bus.items() if len(ev) >= MIN_TRADE_EVENTS}
    if dropped:
        print(f"Dropped buses with insufficient real trade volume (<{MIN_TRADE_EVENTS} events): "
              f"{ {b: n for b, n in dropped.items()} } -- too little real rooftop-PV activity to evaluate.")

    records = []
    for bus, events in events_by_bus.items():
        for day, day_events in _daily_windows(events).items():
            records.append(window_reliability_score(day_events, TradeWeights()))
    return records, events_by_bus, hourly


def learn_trade_weights():
    records, events_by_bus, hourly = gather_trade_records()
    result = optimize_trade_weights(records)
    pct = 100 * (1 - result["loss"] / result["baseline_loss"]) if result["baseline_loss"] > 0 else 0.0
    print(f"Learned trade weights: accuracy={result['w_accuracy']:.3f}, timeliness={result['w_timeliness']:.3f}, "
          f"cancellation={result['w_cancellation']:.3f}, dispute={result['w_dispute']:.3f} "
          f"(MSE {result['loss']:.4f} vs. equal-weight baseline {result['baseline_loss']:.4f}, {pct:.1f}% lower error)")
    return TradeWeights(result["w_accuracy"], result["w_timeliness"],
                         result["w_cancellation"], result["w_dispute"]), events_by_bus, hourly


def run_archetype_validation(weights: TradeWeights):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, archetype in ARCHETYPES.items():
        events = archetype_trades(archetype, N_ARCHETYPE_DAYS)
        by_day = _daily_windows(events)
        rep = 0.5
        history = []
        for day in range(N_ARCHETYPE_DAYS):
            day_events = by_day.get(day, [])
            _, rep = trade_reputation_update(day_events, rep, weights)
            history.append(rep)
        ax.plot(history, marker="o", markersize=3, label=name)

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("day")
    ax.set_ylabel("trade-reliability reputation")
    ax.set_title("Archetype validation: does the score separate good from bad sellers?")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "trade_reliability_archetypes.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_real_grounded_demo(weights: TradeWeights, events_by_bus: dict):
    fig, ax = plt.subplots(figsize=(8, 5))
    rows = []
    for bus, events in events_by_bus.items():
        if not events:
            continue
        by_day = _daily_windows(events)
        rep = 0.5
        history = []
        for day in sorted(by_day):
            _, rep = trade_reputation_update(by_day[day], rep, weights)
            history.append(rep)
        ax.plot(history, marker="o", markersize=4, label=f"bus {bus}")
        final_stats = window_reliability_score(events, weights)
        rows.append((bus, len(events), round(final_stats["accuracy"], 3), round(final_stats["timeliness"], 3),
                     round(final_stats["cancellation_rate"], 3), round(final_stats["dispute_rate"], 3),
                     round(history[-1], 4)))

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("day")
    ax.set_ylabel("trade-reliability reputation")
    ax.set_title("Real-grounded demo: 5 house-complex buses, 7 real days, hourly contracts")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "trade_reliability_real_data.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, rows


if __name__ == "__main__":
    weights, events_by_bus, hourly = learn_trade_weights()

    out1 = run_archetype_validation(weights)
    print("saved:", out1)

    out2, rows = run_real_grounded_demo(weights, events_by_bus)
    print("saved:", out2)
    print(f"{'bus':>5} {'n_trades':>9} {'accuracy':>9} {'timeliness':>11} {'cancel_rate':>12} {'dispute_rate':>13} {'final_R':>9}")
    for r in rows:
        print(f"{r[0]:>5} {r[1]:>9} {r[2]:>9} {r[3]:>11} {r[4]:>12} {r[5]:>13} {r[6]:>9}")
