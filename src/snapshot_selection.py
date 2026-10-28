"""
Stage 4a: deterministic snapshot selection for the grid-impact experiment.
See P2P_ALLOCATION_MODEL_SPEC.md (Revision 4) Sec. 6(b) and the Stage 4
plan's approved refinement: day 0 is excluded from the candidate pool,
because the reliability gate (src/reliability_gate.py's score_seller)
requires the PRIOR day's window, which day 0 does not have.

Reuses existing, unmodified functions only -- nothing here duplicates
trade_simulator.archetype_trades, reliability_prediction.events_to_window_
records, or p2p_allocation's ELIGIBLE_SELLER_BUSES / BUS_ARCHETYPE_
ASSIGNMENT / bus_seed. This module only composes them.

Selection rule, stated precisely: among all (day, hour) slots with
day >= 1, across the 8 eligible buses' full 30-day evaluation
trajectories, select the slot with the MAXIMUM aggregate offered energy
and the slot with the MINIMUM NONZERO aggregate offered energy. Computed
from generation data alone, before any policy/gating logic runs. Ties
are broken by first occurrence in (day ascending, hour ascending) order
-- a deterministic, stated convention, not an arbitrary one.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.trade_simulator import archetype_trades, ARCHETYPES, DAYLIGHT_HOURS
from src.reliability_prediction import events_to_window_records, SellerWindowRecord
from src.p2p_allocation import ELIGIBLE_SELLER_BUSES, BUS_ARCHETYPE_ASSIGNMENT, bus_seed

EVAL_N_DAYS = 30


@dataclass(frozen=True)
class SelectedSnapshot:
    """One fully-detailed selected snapshot: which (day, hour), how much
    each eligible bus offered at that slot, and each bus's prior-day
    (day-1) feature record for the reliability gate -- or None if (which
    should never happen for day >= 1 given this project's synthetic
    generator, but is not assumed) no prior-day record exists."""
    day: int
    hour: int
    aggregate_offered_kWh: float
    per_bus_offers_kWh: dict[int, float]
    per_bus_feature_records: dict[int, SellerWindowRecord | None]


def _events_by_day(events: list) -> dict[int, list]:
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e.day, []).append(e)
    return by_day


def generate_evaluation_trajectories(n_days: int = EVAL_N_DAYS) -> dict[int, list]:
    """The 8 eligible buses' full synthetic trajectories, each generated
    via bus_seed(bus) = 50000 + bus_index -- the already-approved seed
    formula, unchanged. Returns {bus: [TradeEvent, ...]}."""
    trajectories: dict[int, list] = {}
    for bus in ELIGIBLE_SELLER_BUSES:
        archetype_name = BUS_ARCHETYPE_ASSIGNMENT[bus]
        trajectories[bus] = archetype_trades(ARCHETYPES[archetype_name], n_days, seed=bus_seed(bus))
    return trajectories


def aggregate_offered_by_slot(trajectories: dict[int, list]) -> list[tuple[int, int, float]]:
    """Returns [(day, hour, aggregate_offered_kWh), ...] for every (day, hour)
    slot with day >= 1 -- day 0 is excluded here, at the source, not
    filtered out later, so it can never accidentally leak into a selection
    result. Order is (day ascending, hour ascending), which is also the
    deterministic tie-break order used by select_snapshots below.
    """
    events_by_day_by_bus = {bus: _events_by_day(events) for bus, events in trajectories.items()}
    n_days = max(max(d for d in by_day) for by_day in events_by_day_by_bus.values()) + 1

    slots = []
    for day in range(1, n_days):  # day 0 excluded: no prior-day history for the gate
        for hour in DAYLIGHT_HOURS:
            total = 0.0
            for bus, by_day in events_by_day_by_bus.items():
                day_events = by_day.get(day, [])
                total += sum(e.delivered_kWh for e in day_events if e.hour == hour)
            slots.append((day, hour, total))
    return slots


def select_snapshots(slot_aggregates: list[tuple[int, int, float]]
                      ) -> tuple[tuple[int, int, float], tuple[int, int, float]]:
    """Pure selection logic, deliberately separated from data generation so
    it can be unit-tested directly with small, hand-crafted inputs
    (including a deliberate zero-aggregate slot, and a day-0 slot that
    must never be passed in -- that exclusion happens in
    aggregate_offered_by_slot, not here, but this function still defends
    itself: see the explicit day>=1 check below).

    Returns (max_snapshot, min_nonzero_snapshot), each a (day, hour, value)
    tuple from the input list. Ties broken by first occurrence in input
    order (callers pass (day ascending, hour ascending)-ordered lists, so
    this is a deterministic, stated tie-break, not an arbitrary one).

    Raises ValueError if the input is empty, if any slot has day < 1 (this
    function must not be handed a day-0 candidate at all), or if no
    nonzero-aggregate slot exists (the minimum-NONZERO selection is
    undefined in that case).
    """
    if not slot_aggregates:
        raise ValueError("no candidate snapshots available (empty slot_aggregates)")
    for day, hour, value in slot_aggregates:
        if day < 1:
            raise ValueError(
                f"day-0 slot (day={day}, hour={hour}) passed to select_snapshots -- day 0 has no "
                f"prior-day history for the reliability gate and must be excluded before this call"
            )

    max_snapshot = max(slot_aggregates, key=lambda s: s[2])
    nonzero = [s for s in slot_aggregates if s[2] > 0.0]
    if not nonzero:
        raise ValueError("no snapshot with nonzero aggregate offered energy exists -- "
                          "minimum-nonzero selection is undefined")
    min_nonzero_snapshot = min(nonzero, key=lambda s: s[2])
    return max_snapshot, min_nonzero_snapshot


def build_snapshot_detail(day: int, hour: int, trajectories: dict[int, list]) -> SelectedSnapshot:
    """Fills in per-bus offers and per-bus prior-day (day-1) feature
    records for one selected (day, hour) slot."""
    per_bus_offers: dict[int, float] = {}
    per_bus_feature_records: dict[int, SellerWindowRecord | None] = {}

    for bus, events in trajectories.items():
        by_day = _events_by_day(events)

        this_day_events = [e for e in by_day.get(day, []) if e.hour == hour]
        per_bus_offers[bus] = sum(e.delivered_kWh for e in this_day_events)

        prior_day_events = by_day.get(day - 1, [])
        prior_day_records = events_to_window_records(f"bus{bus}", {day - 1: prior_day_events})
        per_bus_feature_records[bus] = prior_day_records[0] if prior_day_records else None

    aggregate = sum(per_bus_offers.values())
    return SelectedSnapshot(day, hour, aggregate, per_bus_offers, per_bus_feature_records)


def select_primary_snapshots() -> tuple[SelectedSnapshot, SelectedSnapshot]:
    """Top-level orchestration: generate the evaluation population, compute
    slot aggregates (day >= 1 only), select the max and min-nonzero slots,
    and build full per-bus detail for each. Fully deterministic given the
    fixed bus-to-archetype assignment and bus_seed formula -- no new
    randomness is introduced anywhere in this module."""
    trajectories = generate_evaluation_trajectories()
    slots = aggregate_offered_by_slot(trajectories)
    max_slot, min_nonzero_slot = select_snapshots(slots)

    max_snapshot = build_snapshot_detail(max_slot[0], max_slot[1], trajectories)
    min_snapshot = build_snapshot_detail(min_nonzero_slot[0], min_nonzero_slot[1], trajectories)
    return max_snapshot, min_snapshot
