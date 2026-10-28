"""
Generates TradeEvent streams for the trade-reliability layer.

Two sources, used for different purposes:

1) `real_grounded_trades` -- builds hourly commit/deliver events for the 5
   real house-complex buses (13-bus prosumer dataset), using a simple
   trailing-average (persistence) forecast as the "promise" and the actual
   real metered hourly export as the "delivery". Shortfalls/overages here
   are genuine weather/behavior-driven variability from real data, not
   invented. Cancellations and disputes have no real-data analogue, so a
   small, clearly-labelled baseline rate is injected on top.

2) `archetype_trades` -- fully synthetic sellers with distinct behavioral
   profiles (reliable / flaky / strategic-canceller), used to validate that
   the reputation formula in trade_reliability.py actually separates good
   from bad counterparties -- the real data alone can't demonstrate this,
   since none of the 5 real buses are deliberately unreliable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.trade_reliability import TradeEvent

DAYLIGHT_HOURS = list(range(6, 19))  # 06:00-18:00, where solar export is plausible


# ---------------------------------------------------------------------------
# Real-grounded (5 house-complex buses, 7 real days)
# ---------------------------------------------------------------------------

def hourly_export_by_bus(bus_15min_profiles: pd.DataFrame) -> pd.DataFrame:
    """bus_15min_profiles must have columns [bus, timestamp, net_export_MW_per_unit].
    Returns [bus, date, hour, delivered_kWh]."""
    df = bus_15min_profiles.copy()
    df["export_kWh"] = df["net_export_MW_per_unit"].clip(lower=0) * 0.25 * 1000
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    hourly = df.groupby(["bus", "date", "hour"], as_index=False)["export_kWh"].sum()
    hourly = hourly.rename(columns={"export_kWh": "delivered_kWh"})
    return hourly


def real_grounded_trades(hourly: pd.DataFrame, cancellation_prob: float = 0.03,
                          dispute_accuracy_threshold: float = 0.6, frivolous_dispute_prob: float = 0.02,
                          min_trade_kWh: float = 0.05, seed: int = 11) -> dict[int, list[TradeEvent]]:
    """
    Returns {bus: [TradeEvent, ...]}.

    "Promised" uses leave-one-day-out climatology, not a causal trailing
    mean: for each (bus, hour-of-day), promised on day d is the mean of that
    bus's delivery in that hour across all *other* real days. With a causal
    trailing mean, day 0 has zero history and day 1 has a single noisy
    sample to forecast from -- a guaranteed cold-start failure against
    sparse, weather-driven solar generation. Climatology uses all available
    real days for every prediction (still never including the day being
    scored, so it isn't circular), which is also a more realistic model of
    how a solar seller would actually set a commitment in practice: against
    their own known typical output pattern, not a 1-2-day statistical
    forecast.
    """
    rng = np.random.default_rng(seed)
    events_by_bus: dict[int, list[TradeEvent]] = {}

    from src.trade_reliability import delivery_accuracy_ratio

    for bus, bus_df in hourly.groupby("bus"):
        if bus_df["delivered_kWh"].max() <= 0.01:
            continue  # this bus has no active rooftop PV in the real dataset at all

        bus_df = bus_df.sort_values("date")
        dates = sorted(bus_df["date"].unique())
        n_days = len(dates)

        delivered_matrix: dict[int, dict] = {}  # day_idx -> {hour: delivered_kWh}
        for day_idx, d in enumerate(dates):
            delivered_matrix[day_idx] = bus_df[bus_df["date"] == d].set_index("hour")["delivered_kWh"].to_dict()

        events = []
        for day_idx in range(n_days):
            delivered_by_hour = {h: float(delivered_matrix[day_idx].get(h, 0.0)) for h in DAYLIGHT_HOURS}

            promised_by_hour = {}
            for h in DAYLIGHT_HOURS:
                other_days = [float(delivered_matrix[d].get(h, 0.0)) for d in range(n_days) if d != day_idx]
                promised_by_hour[h] = float(np.mean(other_days)) if other_days else delivered_by_hour[h]

            # Pass 2: a shortfall in hour h counts as "on time" if hour h+1
            # delivers enough surplus to cover it (grace period = 1 hour).
            for i, h in enumerate(DAYLIGHT_HOURS):
                promised, delivered = promised_by_hour[h], delivered_by_hour[h]
                if promised <= min_trade_kWh and delivered <= min_trade_kWh:
                    continue  # no economically meaningful commitment this hour (nighttime)

                cancelled = bool(rng.random() < cancellation_prob)
                if cancelled:
                    events.append(TradeEvent(seller=f"bus{bus}", day=day_idx, hour=h,
                                              promised_kWh=max(promised, 0.01), delivered_kWh=0.0,
                                              cancelled=True, delivered_on_time=False,
                                              disputed=bool(rng.random() < 0.5)))
                    continue

                shortfall = max(0.0, promised - delivered)
                if shortfall <= 1e-9:
                    on_time = True
                elif i + 1 < len(DAYLIGHT_HOURS):
                    h_next = DAYLIGHT_HOURS[i + 1]
                    surplus_next = max(0.0, delivered_by_hour[h_next] - promised_by_hour[h_next])
                    on_time = surplus_next >= shortfall
                else:
                    on_time = False

                acc = delivery_accuracy_ratio(max(promised, 0.01), delivered)
                disputed = (acc < dispute_accuracy_threshold) or (not on_time) or (rng.random() < frivolous_dispute_prob)
                events.append(TradeEvent(seller=f"bus{bus}", day=day_idx, hour=h,
                                          promised_kWh=max(promised, 0.01), delivered_kWh=delivered,
                                          cancelled=False, delivered_on_time=on_time, disputed=bool(disputed)))
        events_by_bus[bus] = events

    return events_by_bus


# ---------------------------------------------------------------------------
# Archetype-based synthetic validation
# ---------------------------------------------------------------------------

@dataclass
class SellerArchetype:
    name: str
    cancel_prob: float
    accuracy_mean: float
    accuracy_std: float
    on_time_prob: float
    dispute_accuracy_threshold: float = 0.6
    frivolous_dispute_prob: float = 0.02


ARCHETYPES = {
    "reliable": SellerArchetype("reliable", cancel_prob=0.02, accuracy_mean=0.97, accuracy_std=0.05, on_time_prob=0.95),
    "flaky": SellerArchetype("flaky", cancel_prob=0.15, accuracy_mean=0.75, accuracy_std=0.18, on_time_prob=0.70),
    "strategic_canceller": SellerArchetype("strategic_canceller", cancel_prob=0.25, accuracy_mean=0.95,
                                            accuracy_std=0.05, on_time_prob=0.95),
}


def archetype_trades(archetype: SellerArchetype, n_days: int, nominal_kWh: float = 2.0,
                      seed: int = 0) -> list[TradeEvent]:
    rng = np.random.default_rng(seed)
    events = []
    for day in range(n_days):
        for h in DAYLIGHT_HOURS:
            cancelled = bool(rng.random() < archetype.cancel_prob)
            if cancelled:
                events.append(TradeEvent(seller=archetype.name, day=day, hour=h,
                                          promised_kWh=nominal_kWh, delivered_kWh=0.0,
                                          cancelled=True, delivered_on_time=False,
                                          disputed=bool(rng.random() < 0.5)))
                continue

            ratio = float(np.clip(rng.normal(archetype.accuracy_mean, archetype.accuracy_std), 0.0, 2.0))
            delivered = nominal_kWh * ratio
            on_time = bool(rng.random() < archetype.on_time_prob)

            from src.trade_reliability import delivery_accuracy_ratio
            acc = delivery_accuracy_ratio(nominal_kWh, delivered)
            disputed = ((acc < archetype.dispute_accuracy_threshold) or (not on_time)) and rng.random() < 0.8
            disputed = disputed or (rng.random() < archetype.frivolous_dispute_prob)

            events.append(TradeEvent(seller=archetype.name, day=day, hour=h,
                                      promised_kWh=nominal_kWh, delivered_kWh=delivered,
                                      cancelled=False, delivered_on_time=on_time, disputed=bool(disputed)))
    return events
