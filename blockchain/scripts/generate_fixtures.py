"""
Generates JSON fixtures that cross-validate the Solidity contracts against
the Python reference implementation: the same inputs are fed to both, and
the Hardhat test suite asserts the on-chain output matches this file's
"expected" values (within fixed-point rounding tolerance).

Run from the blockchain/ directory: python generate_fixtures.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.trade_reliability import TradeEvent, TradeWeights, window_reliability_score
from src.reputation_v2 import ConsumerParamsV2, ProsumerParamsV2, consumer_indicators, prosumer_indicators

SCALE = 1_000_000


def scale(x: float) -> int:
    return round(x * SCALE)


# ---------------------------------------------------------------------------
# Trade-reliability fixtures
# ---------------------------------------------------------------------------

trade_scenarios = []

# Scenario A: a mostly-reliable seller -- a few trades, one late, one disputed.
events_a = [
    TradeEvent(seller="A", day=0, hour=8, promised_kWh=2.0, delivered_kWh=1.95,
               cancelled=False, delivered_on_time=True, disputed=False),
    TradeEvent(seller="A", day=0, hour=9, promised_kWh=2.0, delivered_kWh=1.80,
               cancelled=False, delivered_on_time=False, disputed=False),
    TradeEvent(seller="A", day=0, hour=10, promised_kWh=2.0, delivered_kWh=2.10,
               cancelled=False, delivered_on_time=True, disputed=True),
    TradeEvent(seller="A", day=0, hour=11, promised_kWh=1.5, delivered_kWh=0.0,
               cancelled=True, delivered_on_time=False, disputed=False),
]

# Scenario B: a flaky seller -- frequent shortfalls and one cancellation.
events_b = [
    TradeEvent(seller="B", day=1, hour=7, promised_kWh=1.0, delivered_kWh=0.4,
               cancelled=False, delivered_on_time=False, disputed=True),
    TradeEvent(seller="B", day=1, hour=8, promised_kWh=1.0, delivered_kWh=0.0,
               cancelled=True, delivered_on_time=False, disputed=False),
    TradeEvent(seller="B", day=1, hour=9, promised_kWh=1.2, delivered_kWh=1.1,
               cancelled=False, delivered_on_time=True, disputed=False),
]

weight_sets = [
    TradeWeights(0.25, 0.25, 0.25, 0.25),
    TradeWeights(0.4, 0.3, 0.2, 0.1),
]

for label, events in [("A", events_a), ("B", events_b)]:
    for wi, w in enumerate(weight_sets):
        result = window_reliability_score(events, w)
        trade_scenarios.append({
            "label": f"{label}_w{wi}",
            "events": [
                {
                    "promisedKWh": scale(e.promised_kWh),
                    "deliveredKWh": scale(e.delivered_kWh),
                    "cancelled": e.cancelled,
                    "onTime": e.delivered_on_time,
                    "disputed": e.disputed,
                } for e in events
            ],
            "weights": {
                "wAccuracy": scale(w.w_accuracy), "wTimeliness": scale(w.w_timeliness),
                "wCancellation": scale(w.w_cancellation), "wDispute": scale(w.w_dispute),
            },
            "expected": {
                "accuracy": scale(result["accuracy"]), "timeliness": scale(result["timeliness"]),
                "cancellationRate": scale(result["cancellation_rate"]), "disputeRate": scale(result["dispute_rate"]),
                "score": scale(result["score"]),
            },
        })

# ---------------------------------------------------------------------------
# Grid-reputation fixtures (indicators computed the same way reputation_v2.py
# does, from representative real-world-like consumer/prosumer readings)
# ---------------------------------------------------------------------------

grid_scenarios = []

cparams = ConsumerParamsV2(wc1=0.6, wc2=0.4)
consumer_cases = [
    (5.0, 5.0, 5.0),    # at benchmark, average current
    (3.0, 3.5, 5.0),    # low current, under-consuming -> should score well
    (18.0, 9.0, 5.0),   # high current, over-consuming -> should score poorly
]
for ip, ea, ed in consumer_cases:
    i1, i2 = consumer_indicators(ip, ea, ed, cparams)
    score = cparams.wc1 * i1 + cparams.wc2 * i2
    r = 0.5 * score + 0.5 * 0.5  # alpha=beta=0.5, previous reputation = 0.5 seed
    grid_scenarios.append({
        "label": f"consumer_ip{ip}_ea{ea}",
        "indicator1": scale(i1), "indicator2": scale(i2),
        "w1": scale(cparams.wc1), "w2": scale(cparams.wc2),
        "alpha": scale(0.5), "beta": scale(0.5),
        "expectedScore": scale(score), "expectedReputation": scale(r),
    })

pparams = ProsumerParamsV2(wp1=0.6, wp2=0.4)
prosumer_cases = [
    (2.0, 2.0, 0.5, 0.5),   # at-average momentum, self-sufficient
    (0.8, 2.0, 3.0, 1.0),   # low momentum, strong net exporter -> should score well
    (6.0, 2.0, 0.2, 3.0),   # high momentum, import-dependent -> should score poorly
]
for mk, mk_avg, ee, ei in prosumer_cases:
    i1, i2 = prosumer_indicators(mk, mk_avg, ee, ei, pparams)
    score = pparams.wp1 * i1 + pparams.wp2 * i2
    r = 0.5 * score + 0.5 * 0.5
    grid_scenarios.append({
        "label": f"prosumer_mk{mk}_ee{ee}_ei{ei}",
        "indicator1": scale(i1), "indicator2": scale(i2),
        "w1": scale(pparams.wp1), "w2": scale(pparams.wp2),
        "alpha": scale(0.5), "beta": scale(0.5),
        "expectedScore": scale(score), "expectedReputation": scale(r),
    })

out = {"scale": SCALE, "trade_scenarios": trade_scenarios, "grid_scenarios": grid_scenarios}
out_path = os.path.join(os.path.dirname(__file__), "..", "test", "fixtures", "cross_validation.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print("wrote", out_path)
print(f"{len(trade_scenarios)} trade scenarios, {len(grid_scenarios)} grid scenarios")
