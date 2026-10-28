"""
Cost-benefit replication, Section V-A of the base paper (Eq. 11-14, Fig. 5).

The paper's Table 4 cost-component values are not recoverable from the
source PDF (table rendered as an image/garbled text). We use documented,
clearly-labelled assumptions instead:
  CE  = 0.1587 EUR/kWh  (the flat market tariff found in the 13-bus dataset's
                          'Aggregators' sheet)
  PN  = 0.15            (assumed network-reliability cost factor)
  PER = 0.10             (assumed expected-returns cost factor)
  CBC = 0                (blockchain execution cost - deferred to the Phase 2
                          Solidity implementation, where it will be measured
                          directly instead of assumed)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.cost_model import CostParams, cost_comparison

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PARAMS = CostParams(CE=0.1587, PN=0.15, PER=0.10, CBC=0.0)


def run():
    units = list(np.linspace(1, 100, 50))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # (a) existing vs proposed cost, for a representative (Rc, Rp) combination
    for rc, rp, style in [(0.5, 0.5, "--"), (0.95, 0.97, "-")]:
        result = cost_comparison(units, PARAMS, consumer_reputation=rc, prosumer_reputation=rp)
        axes[0].plot(result["units_kWh"], result["proposed_cost"], style,
                     label=f"proposed (Rc={rc}, Rp={rp})")
    existing = cost_comparison(units, PARAMS, consumer_reputation=0.5, prosumer_reputation=0.5)["existing_cost"]
    axes[0].plot(units, existing, "k:", label="existing network")
    axes[0].set_xlabel("units sold (kWh)")
    axes[0].set_ylabel("total prosumer cost (EUR)")
    axes[0].set_title("(a) Existing vs. proposed cost")
    axes[0].legend(fontsize=8)

    # (b) high-reputed prosumer (Rp > 0.95) selling to consumers with Rc 0..1
    rc_range = np.linspace(0.0, 1.0, 6)
    for rc in rc_range:
        result = cost_comparison(units, PARAMS, consumer_reputation=rc, prosumer_reputation=0.97)
        axes[1].plot(result["units_kWh"], result["proposed_cost"], label=f"Rc={rc:.1f}")
    axes[1].plot(units, existing, "k:", label="existing network")
    axes[1].set_xlabel("units sold (kWh)")
    axes[1].set_ylabel("total cost (EUR)")
    axes[1].set_title("(b) High-reputed prosumer (Rp=0.97), varying consumer Rc")
    axes[1].legend(fontsize=7)

    fig.suptitle("Cost-benefit analysis (Fig. 5 analogue, base-paper model)")
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "cost_benefit.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print("saved:", run())
