"""
Trade-reliability reputation layer: a second, independent reputation
dimension answering "will this counterparty honor a specific trade?" --
as opposed to Rc/Rp (src/reputation_v2.py), which answer "does this
participant's consumption/generation pattern help or hurt the grid?"

A seller could have excellent grid behavior but be flaky about honoring
commitments, or vice versa -- the two scores are kept separate by design
(per project decision) rather than blended into one number.

Four measurable per-trade metrics, each a ratio already bounded in [0,1]:
    delivery_accuracy : 1 - |delivered - promised| / promised, clipped
    timeliness        : delivered within the hour, or within a grace
                         period on a following hour, else counted as a miss
    cancellation       : whether the seller withdrew the commitment before
                         the delivery hour (tracked as a rate over a window)
    dispute            : whether the buyer formally disputed the trade
                         (auto-triggered on severe accuracy/timeliness
                         failure, plus a small injected rate of
                         independent/frivolous disputes)

Because all four raw indicators are already ratios in [0,1], no squashing
is needed before combining (unlike Rc/Rp, whose raw physical-unit terms had
to be squashed first) -- the weighted sum is bounded in [0,1] by
construction as long as the weights sum to 1, and the moving average stays
bounded for the same convexity reason used in reputation_v2.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TradeEvent:
    seller: str
    day: int
    hour: int
    promised_kWh: float
    delivered_kWh: float
    cancelled: bool
    delivered_on_time: bool
    disputed: bool


@dataclass
class TradeWeights:
    w_accuracy: float = 0.25
    w_timeliness: float = 0.25
    w_cancellation: float = 0.25
    w_dispute: float = 0.25

    def normalized(self) -> "TradeWeights":
        total = self.w_accuracy + self.w_timeliness + self.w_cancellation + self.w_dispute
        if total == 0:
            return TradeWeights(0.25, 0.25, 0.25, 0.25)
        return TradeWeights(self.w_accuracy / total, self.w_timeliness / total,
                             self.w_cancellation / total, self.w_dispute / total)


def delivery_accuracy_ratio(promised_kWh: float, delivered_kWh: float, floor_kWh: float = 0.05) -> float:
    """1 - relative error, floored denominator so a near-zero commitment
    (e.g. a few Wh of edge-of-daylight noise) can't blow the relative error
    up past any amount from a tiny absolute difference (the usual MAPE
    near-zero-denominator problem, fixed the usual way: cap the
    denominator at a minimum economically-meaningful trade size)."""
    if promised_kWh <= 0 and delivered_kWh <= 0:
        return 1.0
    denom = max(promised_kWh, floor_kWh)
    return max(0.0, 1.0 - abs(delivered_kWh - promised_kWh) / denom)


def window_reliability_score(events: list[TradeEvent], weights: TradeWeights) -> dict:
    """
    Aggregate a window of trade events (e.g. one seller's events for one day,
    or a rolling N-day window) into the four bounded indicators plus the
    combined score.

    Accuracy is computed as a ratio-of-sums (total delivered / total
    promised across the window), not a mean of per-event ratios. With many
    small, spiky hourly commitments, averaging per-hour ratios lets a
    handful of near-zero-promised hours dominate the result (a single hour
    can swing from 0% to 400%+ "error" on a few Wh of noise); the ratio of
    totals is far less noisy and also matches how a real commitment is
    actually graded -- against the day's total, not an hour-by-hour curve.
    Cancelled trades contribute their full promised amount with 0 delivered,
    so a cancellation still counts against the magnitude accuracy as well as
    the separate cancellation-rate indicator below.
    """
    if not events:
        return {"accuracy": 1.0, "timeliness": 1.0, "cancellation_rate": 0.0,
                "dispute_rate": 0.0, "score": 1.0, "n": 0}

    total_promised = sum(e.promised_kWh for e in events)
    total_delivered = sum(e.delivered_kWh for e in events)
    accuracy = delivery_accuracy_ratio(total_promised, total_delivered)

    on_time_flags = [1.0 if (not e.cancelled and e.delivered_on_time) else 0.0 for e in events]
    cancelled_flags = [1.0 if e.cancelled else 0.0 for e in events]
    disputed_flags = [1.0 if e.disputed else 0.0 for e in events]

    n = len(events)
    timeliness = sum(on_time_flags) / n
    cancellation_rate = sum(cancelled_flags) / n
    dispute_rate = sum(disputed_flags) / n

    w = weights.normalized()
    score = (w.w_accuracy * accuracy
             + w.w_timeliness * timeliness
             + w.w_cancellation * (1 - cancellation_rate)
             + w.w_dispute * (1 - dispute_rate))
    return {"accuracy": accuracy, "timeliness": timeliness, "cancellation_rate": cancellation_rate,
            "dispute_rate": dispute_rate, "score": score, "n": n}


def trade_reputation_update(events: list[TradeEvent], previous_reputation: float,
                             weights: TradeWeights, alpha: float = 0.5, beta: float = 0.5) -> tuple[float, float]:
    """Same Eq. 2 moving-average structure as the grid-behavior score, applied
    to this window's bounded trade-reliability score. Stays in [0,1]."""
    result = window_reliability_score(events, weights)
    s = result["score"]
    r = alpha * s + beta * previous_reputation
    return s, r
