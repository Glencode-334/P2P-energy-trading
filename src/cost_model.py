"""
Prosumer cost-benefit model, Section V-A of the base paper (Eq. 11-14).

Compares the cost incurred by a prosumer delivering u kWh:
  - in the existing (non-reputation) network                 -> Cp   (Eq. 11-12)
  - under the proposed reputation-integrated scheme           -> Cp'  (Eq. 13-14)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostParams:
    CE: float   # energy production cost, per kWh
    PN: float   # network-reliability cost factor
    PER: float  # expected-returns cost factor
    CBC: float = 0.0  # blockchain (smart contract) execution cost, flat per transaction


def existing_network_cost(units_kWh: float, params: CostParams) -> float:
    """Eq. 11-12: Cp = CE*u + CN + CER, with CN = CE*u*PN, CER = CE*u*PER."""
    CN = params.CE * units_kWh * params.PN
    CER = params.CE * units_kWh * params.PER
    return params.CE * units_kWh + CN + CER


def reputation_network_cost(units_kWh: float, params: CostParams,
                             consumer_reputation: float, prosumer_reputation: float) -> float:
    """
    Eq. 13-14: Cp' = CE*u + CN' + CER' + CBC
        CN'  = CE*u*PN*(1 - Rc)
        CER' = CE*u*PER*Rp
    `consumer_reputation` (Rc) and `prosumer_reputation` (Rp) are normalized
    to [0, 1].
    """
    CN_prime = params.CE * units_kWh * params.PN * (1 - consumer_reputation)
    CER_prime = params.CE * units_kWh * params.PER * prosumer_reputation
    return params.CE * units_kWh + CN_prime + CER_prime + params.CBC


def cost_comparison(units_kWh_range: list[float], params: CostParams,
                     consumer_reputation: float, prosumer_reputation: float) -> dict[str, list[float]]:
    existing = [existing_network_cost(u, params) for u in units_kWh_range]
    proposed = [reputation_network_cost(u, params, consumer_reputation, prosumer_reputation) for u in units_kWh_range]
    return {"units_kWh": units_kWh_range, "existing_cost": existing, "proposed_cost": proposed}
