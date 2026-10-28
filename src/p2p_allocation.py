"""
Stage 1 of the P2P allocation layer -- see P2P_ALLOCATION_MODEL_SPEC.md
(Revision 4) for the full design. Implements ONLY what Stage 1 scopes:

  - buyer-request / seller-offer / settlement-record data structures
  - a general, capacity-constrained settlement primitive
  - the no-gating "matched-snapshot baseline" (MSB) policy: same-bus
    self-matching, 100% subscription, no reliability gating, no
    curtailment, no reassignment (all later stages)

Deliberately excludes pandapower. This module is pure ledger bookkeeping;
feeding its output into a power-flow run is a later stage's job, and
nothing here imports or references pandapower.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Eligible P2P seller buses: CIGRE MV's 8 PV buses. `WKA 7` (1.5 MW wind) is
# excluded -- REVIEW_PHASE_A_B_METHODOLOGY.md found it ~150x the capacity of
# the smallest PV bus, too large to represent a household-scale P2P seller.
# Do not add it back without revisiting that finding.
ELIGIBLE_SELLER_BUSES: tuple[int, ...] = (3, 4, 5, 6, 8, 9, 10, 11)

# Bus-to-archetype round robin, fixed per spec Sec. 6(a). No RNG involved.
BUS_ARCHETYPE_ASSIGNMENT: dict[int, str] = {
    3: "reliable", 4: "flaky", 5: "strategic_canceller", 6: "reliable",
    8: "flaky", 9: "strategic_canceller", 10: "reliable", 11: "flaky",
}

# Documented floating-point tolerance for all accounting-identity checks.
FLOAT_TOLERANCE = 1e-9


def bus_seed(bus_index: int) -> int:
    """Approved seed-derivation formula, spec Sec. 6(b): bus_seed = 50000 +
    bus_index. Reused exactly as specified -- not changed by this stage."""
    return 50000 + bus_index


def _require_finite_nonnegative(value: float, field_name: str) -> None:
    """Shared validation used everywhere a numeric input must be a finite,
    non-negative quantity. Uses math.isfinite() explicitly -- NaN and +-inf
    must never be caught by a bare `< 0` comparison, since any comparison
    involving NaN is False in Python (NaN < 0 is False, so a naive guard
    would silently let NaN through) and `inf` is not negative either."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def kwh_to_mw(energy_kWh: float, hours: float = 1.0) -> float:
    """P_MW = E_kWh / (hours * 1000), per spec Sec. 1.1. Assumes constant
    power over the interval -- that is a stated modeling assumption, not a
    law, and is documented here once rather than inlined ad hoc elsewhere.

    Rejects non-finite or negative energy, and non-finite or non-positive
    duration, with a clear ValueError -- rather than an incidental
    ZeroDivisionError (hours=0) or a silently returned NaN/inf/negative
    result (negative or non-finite hours; non-finite energy)."""
    if not math.isfinite(energy_kWh):
        raise ValueError(f"energy_kWh must be finite, got {energy_kWh}")
    if energy_kWh < 0:
        raise ValueError(f"energy_kWh must be >= 0, got {energy_kWh}")
    if not math.isfinite(hours):
        raise ValueError(f"hours must be finite, got {hours}")
    if hours <= 0:
        raise ValueError(f"hours must be > 0, got {hours}")
    return energy_kWh / (hours * 1000.0)


@dataclass(frozen=True)
class SellerOffer:
    seller_bus: int
    offered_kWh: float
    snapshot_id: str

    def __post_init__(self):
        _require_finite_nonnegative(self.offered_kWh, "offered_kWh")


@dataclass(frozen=True)
class BuyerRequest:
    buyer_bus: int
    seller_bus: int
    requested_kWh: float
    snapshot_id: str

    def __post_init__(self):
        _require_finite_nonnegative(self.requested_kWh, "requested_kWh")


@dataclass(frozen=True)
class SettlementRecord:
    """One buyer-seller settlement outcome for one snapshot. The ledger
    identity (requested = credited + unmet) is enforced at construction,
    not just checked later by a test."""
    buyer_bus: int
    seller_bus: int
    requested_kWh: float
    credited_kWh: float
    unmet_kWh: float
    snapshot_id: str

    def __post_init__(self):
        # Finiteness is checked FIRST, for all three energy fields, before
        # any arithmetic comparison -- NaN would otherwise silently defeat
        # both checks below, since every comparison with NaN is False (a
        # broken identity like 10 != 4+NaN would not raise, and a negative
        # value sitting next to a NaN would not be caught either).
        for field_name, value in (("requested_kWh", self.requested_kWh),
                                   ("credited_kWh", self.credited_kWh),
                                   ("unmet_kWh", self.unmet_kWh)):
            if not math.isfinite(value):
                raise ValueError(
                    f"{field_name} must be finite for seller {self.seller_bus} -> buyer {self.buyer_bus}, "
                    f"got {value}"
                )

        if abs(self.requested_kWh - (self.credited_kWh + self.unmet_kWh)) > FLOAT_TOLERANCE:
            raise ValueError(
                f"ledger identity violated for seller {self.seller_bus} -> buyer {self.buyer_bus}: "
                f"requested={self.requested_kWh}, credited={self.credited_kWh}, unmet={self.unmet_kWh}"
            )
        if self.credited_kWh < -FLOAT_TOLERANCE or self.unmet_kWh < -FLOAT_TOLERANCE:
            raise ValueError(
                f"negative credited/unmet for seller {self.seller_bus} -> buyer {self.buyer_bus}: "
                f"credited={self.credited_kWh}, unmet={self.unmet_kWh}"
            )


def allocate_seller_capacity(seller_bus: int, offered_kWh: float,
                              requests: list[BuyerRequest]) -> list[SettlementRecord]:
    """
    General capacity-constrained settlement primitive: splits one seller's
    offered_kWh across possibly-multiple buyer requests. Processes requests
    in a fixed, deterministic order (ascending buyer_bus) regardless of the
    order they're passed in -- no hidden randomness, no dependence on input
    list order. Needed as a general primitive now because later stages
    (reassignment) reuse it with more than one buyer per seller; Stage 1's
    own policy below only ever calls it with exactly one.

    Enforces, by construction: sum(credited) <= offered_kWh (never
    over-credits a seller), and requested == credited + unmet for every
    record (via SettlementRecord's own invariant check).

    Eligibility is enforced HERE, not only in a calling policy: `seller_bus`
    must be in ELIGIBLE_SELLER_BUSES, so `WKA 7` (or any other ineligible
    bus) cannot be allocated energy through this primitive even by code
    that bypasses no_gating_baseline_policy -- an earlier version only
    checked this one level up, which meant calling this function directly
    could silently process an ineligible seller. There is no legitimate
    reason for any caller, present or future, to allocate capacity for a
    bus outside the approved set, so the restriction is unconditional here.

    Also rejects duplicate (buyer_bus, seller_bus, snapshot_id) request
    keys: a given buyer submitting two separate requests to the same
    seller for the same snapshot is treated as invalid input, not silently
    resolved by whichever order they happen to be processed in.
    """
    if seller_bus not in ELIGIBLE_SELLER_BUSES:
        raise ValueError(
            f"seller_bus {seller_bus} is not an eligible P2P seller (e.g. WKA7=7 is excluded); "
            f"eligible buses are {ELIGIBLE_SELLER_BUSES}"
        )
    # Validated directly here (via math.isfinite, not a bare `< 0`), even
    # though SellerOffer/BuyerRequest's own __post_init__ already validate
    # this at construction time -- offered_kWh and req.requested_kWh are
    # plain floats at this point, not guaranteed to have come from a
    # validated dataclass, so this function defends itself rather than
    # trusting the caller.
    _require_finite_nonnegative(offered_kWh, "offered_kWh")

    remaining = offered_kWh
    records = []
    seen_keys = set()
    for req in sorted(requests, key=lambda r: r.buyer_bus):
        if req.seller_bus != seller_bus:
            raise ValueError(f"request for seller {req.seller_bus} passed to seller {seller_bus}'s allocation")
        _require_finite_nonnegative(req.requested_kWh, "requested_kWh")
        key = (req.buyer_bus, req.seller_bus, req.snapshot_id)
        if key in seen_keys:
            raise ValueError(
                f"duplicate request for (buyer_bus, seller_bus, snapshot_id)={key} -- "
                f"each buyer may submit at most one request per seller per snapshot"
            )
        seen_keys.add(key)
        credited = min(req.requested_kWh, remaining)
        unmet = req.requested_kWh - credited
        records.append(SettlementRecord(req.buyer_bus, seller_bus, req.requested_kWh, credited, unmet, req.snapshot_id))
        remaining -= credited
    return records


def no_gating_baseline_policy(seller_offers: dict[int, float], snapshot_id: str) -> list[SettlementRecord]:
    """
    The Stage-1 'matched-snapshot baseline' (MSB), spec Sec. 3: same-bus
    self-matching at 100% subscription, no reliability gating, no
    curtailment, no reassignment. Every eligible seller bus's co-located
    buyer (same bus index, per spec Sec. 5) requests exactly 100% of that
    seller's offered generation.

    seller_offers: {seller_bus: offered_kWh}. Keys must be a subset of
    ELIGIBLE_SELLER_BUSES -- checked explicitly here (giving one clear
    error naming every ineligible bus in the input, rather than failing on
    the first one encountered) and again, unconditionally, inside
    allocate_seller_capacity -- so `WKA 7` (or any other ineligible bus)
    cannot enter the ledger through this function or by calling the
    lower-level primitive directly.
    """
    unknown = set(seller_offers) - set(ELIGIBLE_SELLER_BUSES)
    if unknown:
        raise ValueError(f"seller_offers contains ineligible bus(es) (e.g. WKA7=7 must never appear): {unknown}")

    records = []
    for seller_bus, offered_kWh in seller_offers.items():
        request = BuyerRequest(buyer_bus=seller_bus, seller_bus=seller_bus,
                                requested_kWh=offered_kWh, snapshot_id=snapshot_id)
        records += allocate_seller_capacity(seller_bus, offered_kWh, [request])
    return records


def fulfillment_rate(records: list[SettlementRecord]) -> float | None:
    """
    Ratio-of-sums fulfillment rate, spec Sec. 5:
        sum(credited_kWh) / sum(requested_kWh)
    over all records -- NOT a mean of per-record ratios (matches the
    project's existing trade_reliability.delivery_accuracy_ratio
    convention of ratio-of-sums over mean-of-ratios).

    Returns None (undefined) when total requested energy is zero -- an
    explicit, documented choice, never a silent 0/1 or a ZeroDivisionError.
    """
    total_requested = sum(r.requested_kWh for r in records)
    total_credited = sum(r.credited_kWh for r in records)
    if total_requested == 0:
        return None
    return total_credited / total_requested


def buyer_full_fulfillment_rate(records: list[SettlementRecord]) -> float | None:
    """Supplementary metric, spec Sec. 5: fraction of BUYERS (a count, not a
    kWh sum) whose unmet_kWh is zero. None if there are no records at all."""
    if not records:
        return None
    fully_met = sum(1 for r in records if abs(r.unmet_kWh) <= FLOAT_TOLERANCE)
    return fully_met / len(records)


# ---------------------------------------------------------------------------
# Stage 2: reliability-gated policies (Policy 0 / Policy 2).
#
# Everything above this line is Stage 1 and is FROZEN -- nothing below
# modifies any Stage 1 function or dataclass. Gating decisions are kept in
# a separate dataclass (GatingDecision), never merged into SettlementRecord,
# so Stage 1's frozen ledger shape never changes.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GatingDecision:
    """One seller bus's accept/reject decision for one snapshot. Kept
    entirely separate from SettlementRecord (Stage 1, frozen)."""
    seller_bus: int
    score: float
    threshold: float
    accepted: bool

    def __post_init__(self):
        if not math.isfinite(self.score):
            raise ValueError(f"score must be finite for seller {self.seller_bus}, got {self.score}")
        if self.score < 0.0 or self.score > 1.0:
            raise ValueError(f"score must be in [0, 1] for seller {self.seller_bus}, got {self.score}")
        if not math.isfinite(self.threshold):
            raise ValueError(f"threshold must be finite, got {self.threshold}")
        if self.threshold < 0.0 or self.threshold > 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        if self.accepted != (self.score >= self.threshold):
            raise ValueError(
                f"accepted={self.accepted} is inconsistent with score={self.score} >= "
                f"threshold={self.threshold} for seller {self.seller_bus}"
            )


def make_gating_decision(seller_bus: int, score: float, threshold: float) -> GatingDecision:
    """Spec Sec. 7's threshold contract: accept iff score >= threshold."""
    return GatingDecision(seller_bus=seller_bus, score=score, threshold=threshold, accepted=(score >= threshold))


def _require_valid_subscription_fraction(value, field_name: str = "subscription_fraction") -> None:
    """Shared validation for subscription_fraction: must be a finite real
    number in [0.0, 1.0]. Checked explicitly, at the start of every public
    function that accepts this parameter -- never left to an incidental
    catch from a downstream dataclass (policy_3_fulfillment_rate in
    particular does no dataclass construction at all, so without this it
    had no protection whatsoever).

    bool is rejected even though Python treats it as a subclass of int
    (True == 1, False == 0): a boolean here almost always means a caller
    passed the wrong kind of flag by mistake, not a deliberate 100%/0%
    subscription level, so it is treated as an invalid type, not silently
    accepted as 1.0/0.0.

    Raises TypeError for any non-numeric value (including bool and
    strings) -- a single, consistent exception type for "wrong kind of
    value" -- and ValueError for a correctly-typed number that is
    non-finite or outside [0.0, 1.0], mirroring the finite/range split
    already used by GatingDecision's own score and threshold checks."""
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a real number in [0.0, 1.0], not a bool ({value!r})")
    if not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number in [0.0, 1.0], got {type(value).__name__}: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {value}")


def reliability_gated_policy(seller_offers: dict[int, float], scores: dict[int, float], threshold: float,
                              snapshot_id: str, apply_curtailment: bool, subscription_fraction: float = 1.0
                              ) -> tuple[list[SettlementRecord], list[GatingDecision]]:
    """
    Stage 2 shared policy logic (spec Sec. 3). Same-bus self-matching --
    each seller's co-located buyer requests `subscription_fraction *
    offered_kWh` (100% subscription by default, identical to
    no_gating_baseline_policy's request construction at the default) --
    but each seller's offer is first subject to a reliability-gating
    decision computed by make_gating_decision.

    `subscription_fraction` is a backward-compatible addition for Stage 3
    (spec Sec. 5/6's 50%-subscription sensitivity scenario): every
    existing caller that omits it gets exactly the prior behavior
    (subscription_fraction=1.0), unchanged.

    apply_curtailment=False -> Policy 0 (no-curtailment control): decisions
      are computed and returned, but every seller's REAL offered_kWh is
      used for allocation regardless of the decision. Settlement records
      are expected to equal no_gating_baseline_policy's exactly when
      subscription_fraction=1.0, for the same seller_offers (the approved
      equivalence requirement).
    apply_curtailment=True -> Policy 2: a rejected seller's offered_kWh is
      forced to 0.0 before allocation. The buyer's REQUEST still reflects
      `subscription_fraction * offered_kWh` (what they actually wanted);
      only the seller's available capacity is curtailed, so a rejection
      shows up as fully unmet, not as a smaller request.

    Both policies call make_gating_decision identically, so for the same
    (seller_offers, scores, threshold) Policy 0 and Policy 2 always produce
    identical decisions -- this is a structural guarantee (one shared
    decision path), not something that needs separate enforcement.

    seller_offers and scores must share the same key set; any seller_bus in
    seller_offers missing from scores raises ValueError (missing required
    seller history, spec approved decision #6) rather than defaulting to
    accept or reject.
    """
    _require_valid_subscription_fraction(subscription_fraction)
    missing = set(seller_offers) - set(scores)
    if missing:
        raise ValueError(f"missing reliability score for seller bus(es): {missing}")

    records: list[SettlementRecord] = []
    decisions: list[GatingDecision] = []
    for seller_bus, offered_kWh in seller_offers.items():
        decision = make_gating_decision(seller_bus, scores[seller_bus], threshold)
        decisions.append(decision)
        effective_offer = offered_kWh if (decision.accepted or not apply_curtailment) else 0.0
        request = BuyerRequest(buyer_bus=seller_bus, seller_bus=seller_bus,
                                requested_kWh=offered_kWh * subscription_fraction, snapshot_id=snapshot_id)
        records += allocate_seller_capacity(seller_bus, effective_offer, [request])
    return records, decisions


def policy_0_no_curtailment_control(seller_offers: dict[int, float], scores: dict[int, float],
                                     threshold: float, snapshot_id: str, subscription_fraction: float = 1.0
                                     ) -> tuple[list[SettlementRecord], list[GatingDecision]]:
    """Spec Sec. 3, Policy 0: gating decisions computed and returned, but
    physical offers are never curtailed -- isolates the effect of running
    the gating decision alone, with no physical consequence."""
    _require_valid_subscription_fraction(subscription_fraction)
    return reliability_gated_policy(seller_offers, scores, threshold, snapshot_id,
                                     apply_curtailment=False, subscription_fraction=subscription_fraction)


def policy_2_reliability_gated(seller_offers: dict[int, float], scores: dict[int, float],
                                threshold: float, snapshot_id: str, subscription_fraction: float = 1.0
                                ) -> tuple[list[SettlementRecord], list[GatingDecision]]:
    """Spec Sec. 3, Policy 2: rejected sellers' offered_kWh is curtailed to
    zero before Stage 1's allocation machinery runs."""
    _require_valid_subscription_fraction(subscription_fraction)
    return reliability_gated_policy(seller_offers, scores, threshold, snapshot_id,
                                     apply_curtailment=True, subscription_fraction=subscription_fraction)


# ---------------------------------------------------------------------------
# Stage 3: reassignment (Policy 3).
#
# Everything above this line (Stage 1 AND Stage 2) is unchanged in
# behavior for every existing caller -- `subscription_fraction` was added
# to the three Stage 2 functions above with a default of 1.0, so no
# previously-passing call site's output changes. Nothing below modifies
# any Stage 1 function or dataclass.
# ---------------------------------------------------------------------------

def policy_3_reassignment(seller_offers: dict[int, float], scores: dict[int, float], threshold: float,
                           snapshot_id: str, subscription_fraction: float = 1.0
                           ) -> tuple[list[SettlementRecord], list[GatingDecision]]:
    """
    Spec Sec. 5, Policy 3: identical gating decisions and identical
    curtailment to Policy 2 (rejected sellers' offered_kWh forced to 0),
    plus capacity-constrained ledger reassignment of a rejected buyer's
    unmet demand to other ACCEPTED eligible sellers' spare capacity:

        Spare_{s',t} = Offered_{s',t} - sum_b' SettlementCredit_{b',s',t}

    computed AFTER each accepted seller's own co-located buyer is served
    in full (spec Sec. 5's exact formula). Rejected buyers are processed
    in ascending bus-index order; for each, candidates are walked in
    ascending bus-index order (skipping rejected sellers), consuming a
    shared, cumulatively-decreasing remaining_spare pool, until the
    buyer's unmet demand is filled or every candidate is exhausted.

    At subscription_fraction=1.0 (the primary scenario), spec Sec. 5's
    derivation PROVES every accepted seller's spare capacity is always
    exactly zero -- this function then produces output structurally
    identical to policy_2_reliability_gated's (acceptance test 12).
    subscription_fraction=0.5 (the sensitivity scenario) is the only
    condition under which reassignment can place any kWh.

    IMPORTANT ledger-accounting subtlety, found while implementing this:
    a reassigned buyer ends up with MULTIPLE SettlementRecords (their home
    seller's, plus one per candidate that supplied any credit). Each
    record's own requested_kWh is internally consistent for THAT record
    alone (SettlementRecord's own ledger-identity check enforces this),
    but a candidate record's requested_kWh is the REMAINING unmet carried
    in from the previous step, not a fresh independent ask -- so summing
    requested_kWh blindly across a reassigned buyer's multiple records
    OVER-COUNTS their true original desire. The Stage 1 fulfillment_rate()
    helper sums requested_kWh across whatever records it's given, so it
    is NOT safe to call directly on this function's raw output once
    reassignment has fired. Use policy_3_fulfillment_rate (below) instead,
    which uses each buyer's own_request_kWh (computed once, from the
    input, independent of how many records a policy produces) as the
    denominator -- the same quantity Policy 2's single-record-per-buyer
    structure already yields via the plain fulfillment_rate() helper, so
    the two remain genuinely comparable ("same shared denominator",
    per spec acceptance test 10/13).
    """
    _require_valid_subscription_fraction(subscription_fraction)
    missing = set(seller_offers) - set(scores)
    if missing:
        raise ValueError(f"missing reliability score for seller bus(es): {missing}")

    decisions = {bus: make_gating_decision(bus, scores[bus], threshold) for bus in seller_offers}
    own_request = {bus: offered * subscription_fraction for bus, offered in seller_offers.items()}

    records: list[SettlementRecord] = []
    remaining_spare: dict[int, float] = {}

    # Step 1: every seller's own co-located buyer, absolute priority --
    # structurally identical to reliability_gated_policy's own loop.
    for seller_bus, offered_kWh in seller_offers.items():
        decision = decisions[seller_bus]
        effective_offer = offered_kWh if decision.accepted else 0.0
        request = BuyerRequest(buyer_bus=seller_bus, seller_bus=seller_bus,
                                requested_kWh=own_request[seller_bus], snapshot_id=snapshot_id)
        own_records = allocate_seller_capacity(seller_bus, effective_offer, [request])
        records += own_records
        if decision.accepted:
            remaining_spare[seller_bus] = offered_kWh - own_records[0].credited_kWh

    # Step 2: reassignment, rejected buyers in ascending order, each
    # walking candidates in ascending order against the shared spare pool.
    rejected_buses = sorted(b for b in seller_offers if not decisions[b].accepted)
    accepted_buses = sorted(b for b in seller_offers if decisions[b].accepted)

    for rejected_bus in rejected_buses:
        remaining_unmet = own_request[rejected_bus]
        for candidate in accepted_buses:
            if remaining_unmet <= FLOAT_TOLERANCE:
                break
            spare = remaining_spare.get(candidate, 0.0)
            if spare <= FLOAT_TOLERANCE:
                continue
            reassignment_request = BuyerRequest(buyer_bus=rejected_bus, seller_bus=candidate,
                                                 requested_kWh=remaining_unmet, snapshot_id=snapshot_id)
            reassignment_records = allocate_seller_capacity(candidate, spare, [reassignment_request])
            credited_here = reassignment_records[0].credited_kWh
            records += reassignment_records
            remaining_spare[candidate] = spare - credited_here
            remaining_unmet -= credited_here

    return records, [decisions[bus] for bus in seller_offers]


def policy_3_fulfillment_rate(seller_offers: dict[int, float], subscription_fraction: float,
                               records: list[SettlementRecord]) -> float | None:
    """
    Fulfillment rate for Policy 3 using the correct, policy-independent
    denominator -- each buyer's own_request_kWh, counted once -- per
    policy_3_reassignment's docstring. The numerator sums credited_kWh
    across every record this policy produced, which never double-counts:
    each credited amount is a genuinely distinct physical allocation,
    enforced by allocate_seller_capacity's own capacity constraint.

    Returns None (undefined) when total requested energy is zero, same
    convention as the Stage 1 fulfillment_rate().
    """
    _require_valid_subscription_fraction(subscription_fraction)
    total_requested = sum(offered * subscription_fraction for offered in seller_offers.values())
    total_credited = sum(r.credited_kWh for r in records)
    if total_requested == 0:
        return None
    return total_credited / total_requested
