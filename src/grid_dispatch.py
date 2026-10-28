"""
Stage 4b: physical dispatch -- converts (seller offers, accept/reject
decisions) into net.sgen.p_mw values for a pandapower network, kept
strictly separate from settlement accounting.

Three concepts, deliberately never conflated (Stage 4 plan Sec. 1/2):
  - Offered energy: Offered_kWh, the synthetic quantity from
    src.trade_simulator.archetype_trades (household-scale, nominal_kWh=2.0
    -- see the scope caveat at the bottom of this docstring).
  - Settlement credit: SettlementRecord.credited_kWh, produced by
    src.p2p_allocation's policy functions. This module never imports
    SettlementRecord and never reads a credited_kWh value.
  - Physical injection: what this module computes and writes to
    net.sgen.p_mw. A function of (Offered_kWh, accepted/rejected) ONLY.

Physical injection rule (derived from the already-approved Tier-1
curtailment model, not invented here):

    accepted (or no gating at all, i.e. MSB) -> inject the full Offered_kWh
    rejected                                 -> inject 0.0

This is why Policy 2 and Policy 3 are required to produce identical
physical dispatch (Stage 3 already proved their accept/reject decisions
are identical; this module makes injection a pure function of those
decisions, never of how a policy's ledger apportions credit on paper) --
and why MSB and Policy 0 are computed by passing `decisions=None` to
compute_physical_injections_kWh in BOTH cases: they are not merely two
calls that happen to agree, they are the same call. This is stated
explicitly rather than left to be discovered, including in the
acceptance tests, where it means the MSB == Policy 0 and Policy 2 ==
Policy 3 checks are confirmatory regression tests of this design choice,
not independent empirical findings.

SCOPE CAVEAT, carried forward from the Stage 4 investigation and
required in every report that cites this module's output: Offered_kWh
comes from archetype_trades(..., nominal_kWh=2.0), a value chosen for
Phase A's ratio-based reliability scoring, never validated as a model of
actual PV-bus output. Empirically (checked directly), the resulting
injections are always a small fraction (roughly 5-25%) of the mapped
CIGRE bus's rated capacity -- never a claim that these buses operate
near their rated PV generation. This module measures the grid's response
to curtailing these modeled household-scale slices, not to curtailing a
full PV bus. It also does not establish that any specific seller's
energy was physically delivered to any specific buyer -- settlement
accounting and physical feasibility are answered by different functions
in different modules, reading different inputs.
"""

from __future__ import annotations

from src.p2p_allocation import ELIGIBLE_SELLER_BUSES, kwh_to_mw, FLOAT_TOLERANCE
from src.grid_simulation import build_cigre_mv_baseline

WKA7_BUS = 7  # Excluded from the seller pool; never appears in any mapping this module produces.


def resolve_sgen_mapping(net) -> dict[int, int]:
    """Maps each eligible seller bus to its unique net.sgen row index, by
    matching net.sgen.bus against ELIGIBLE_SELLER_BUSES -- never assumed
    positional, even though the CIGRE network's sgen rows happen to be in
    bus order today. Raises ValueError if a bus has zero or more than one
    matching sgen row (missing or ambiguous mapping)."""
    mapping: dict[int, int] = {}
    for bus in ELIGIBLE_SELLER_BUSES:
        matches = net.sgen.index[net.sgen["bus"] == bus].tolist()
        if len(matches) == 0:
            raise ValueError(f"no sgen row found for eligible seller bus {bus}")
        if len(matches) > 1:
            raise ValueError(f"multiple sgen rows found for eligible seller bus {bus}: {matches} -- ambiguous mapping")
        mapping[bus] = matches[0]
    return mapping


def capture_rated_capacity_mw(net, sgen_mapping: dict[int, int]) -> dict[int, float]:
    """Reads each eligible bus's PUBLISHED, unmodified sgen.p_mw rating.
    Must be called on a fresh network immediately after
    build_cigre_mv_baseline(), before apply_dispatch_to_network ever runs
    -- that function overwrites this same column, so capturing it first
    (and passing the captured dict around, rather than re-reading
    net.sgen.p_mw later) means the capacity bound used for validation can
    never be corrupted by an earlier dispatch, even if this module were
    ever misused by calling dispatch twice on the same network."""
    return {bus: float(net.sgen.at[idx, "p_mw"]) for bus, idx in sgen_mapping.items()}


def compute_physical_injections_kWh(seller_offers: dict[int, float],
                                     decisions: dict[int, bool] | None) -> dict[int, float]:
    """
    decisions=None -> MSB / Policy 0 physical layer: every eligible bus
      injects its full offer, unconditionally. This is MSB's definition
      and Policy 0's physical behavior -- both are produced by this same
      call, not by two separately-derived results that happen to agree.
    decisions={bus: bool} -> Policy 2 / Policy 3: accepted buses inject
      their full offer, rejected buses inject 0.0. Never derived from a
      SettlementRecord's credited_kWh.
    """
    injections: dict[int, float] = {}
    for bus, offered_kWh in seller_offers.items():
        accepted = True if decisions is None else decisions[bus]
        injections[bus] = offered_kWh if accepted else 0.0
    return injections


def apply_dispatch_to_network(net, injections_kWh: dict[int, float], sgen_mapping: dict[int, int],
                               rated_capacity_mw: dict[int, float]) -> None:
    """
    Mutates net.sgen.p_mw in place for every bus in injections_kWh, as an
    ASSIGNMENT (substituted, never added to the published value, per
    spec Sec. 4). Uses kwh_to_mw(energy_kWh, hours=1.0)
    (src/p2p_allocation.py, reused exactly, not reimplemented), which
    already rejects non-finite or negative energy on its own.

    Additionally validates, before writing, that the resulting MW value
    does not exceed the bus's PUBLISHED rated capacity (from
    rated_capacity_mw, captured before any dispatch -- see
    capture_rated_capacity_mw). Raises ValueError on violation. Never
    clamps, rescales, or silently drops an offending value.

    net.load is never referenced. WKA 7 (bus 7) cannot be modified here:
    sgen_mapping only ever contains ELIGIBLE_SELLER_BUSES keys, which
    excludes bus 7 structurally, not by a runtime check. in_service and
    every other sgen column are left untouched -- only `.p_mw` is written.
    """
    for bus, energy_kWh in injections_kWh.items():
        if bus not in sgen_mapping:
            raise ValueError(f"bus {bus} has no resolved sgen mapping -- cannot dispatch")
        idx = sgen_mapping[bus]
        injection_mw = kwh_to_mw(energy_kWh, hours=1.0)  # raises ValueError on non-finite/negative energy
        rated_mw = rated_capacity_mw[bus]
        if injection_mw > rated_mw + FLOAT_TOLERANCE:
            raise ValueError(
                f"bus {bus}: computed injection {injection_mw:.6f} MW exceeds the mapped sgen "
                f"(index {idx})'s rated capacity {rated_mw:.6f} MW -- refusing to clamp, rescale, "
                f"or silently allow this"
            )
        net.sgen.at[idx, "p_mw"] = injection_mw


def build_dispatched_network(seller_offers: dict[int, float], decisions: dict[int, bool] | None):
    """
    One full Stage 4b scenario, start to finish: a fresh BVB-identical
    network (never reused across scenarios) -> resolve the sgen mapping
    -> capture rated capacities -> compute physical injections (per the
    MSB/Policy-0/Policy-2/Policy-3 rule, via `decisions`) -> apply them.
    Returns the ready-to-solve network; does NOT call pp.runpp -- that
    stays run_power_flow's job (src/grid_simulation.py), kept separate so
    dispatch can be tested and inspected without requiring a full
    power-flow solve.
    """
    net = build_cigre_mv_baseline()
    mapping = resolve_sgen_mapping(net)
    rated_capacity = capture_rated_capacity_mw(net, mapping)
    injections = compute_physical_injections_kWh(seller_offers, decisions)
    apply_dispatch_to_network(net, injections, mapping, rated_capacity)
    return net
