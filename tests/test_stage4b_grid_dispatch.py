"""
Stage 4b acceptance tests: physical dispatch (src/grid_dispatch.py) and
the additive grid_simulation.py extensions (J_V, losses). Plain
assertion-based script, matching the existing Stage 1-4a convention.

Run from the project root: python -I tests/test_stage4b_grid_dispatch.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.grid_dispatch import (
    WKA7_BUS, resolve_sgen_mapping, capture_rated_capacity_mw,
    compute_physical_injections_kWh, apply_dispatch_to_network, build_dispatched_network,
)
from src.grid_simulation import build_cigre_mv_baseline, run_power_flow, voltage_violation_magnitude_jv, VM_PU_MIN, VM_PU_MAX
from src.p2p_allocation import ELIGIBLE_SELLER_BUSES, kwh_to_mw

_checks_run = 0


def check(name: str, condition: bool, detail: str = ""):
    global _checks_run
    _checks_run += 1
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def expect_value_error(name: str, fn):
    try:
        result = fn()
        check(name, False, f"did not raise -- returned {result!r}")
    except ValueError:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised {type(e).__name__} instead of ValueError: {e}")


# ---------------------------------------------------------------------------
# 1. Exact bus-to-generator mapping, including rejection of missing/duplicate
# ---------------------------------------------------------------------------
print("=== 1. Bus-to-sgen mapping ===")
net = build_cigre_mv_baseline()
mapping = resolve_sgen_mapping(net)
check("mapping covers exactly the 8 approved eligible buses, no more, no fewer",
      set(mapping.keys()) == set(ELIGIBLE_SELLER_BUSES), str(mapping.keys()))
for bus, idx in mapping.items():
    check(f"bus {bus} maps to an sgen row whose own .bus field actually equals {bus}",
          int(net.sgen.at[idx, "bus"]) == bus)
check("WKA7 (bus 7) is never a key in the mapping", WKA7_BUS not in mapping)

# Missing mapping: drop bus 3's sgen row entirely.
net_missing = build_cigre_mv_baseline()
net_missing.sgen.drop(net_missing.sgen.index[net_missing.sgen["bus"] == 3], inplace=True)
expect_value_error("resolve_sgen_mapping rejects a network missing bus 3's sgen row",
                    lambda: resolve_sgen_mapping(net_missing))

# Duplicate mapping: add a second sgen row for bus 3.
net_dup = build_cigre_mv_baseline()
dup_row = net_dup.sgen.loc[net_dup.sgen["bus"] == 3].iloc[0].copy()
net_dup.sgen.loc[len(net_dup.sgen)] = dup_row
expect_value_error("resolve_sgen_mapping rejects a network with a duplicate sgen row for bus 3",
                    lambda: resolve_sgen_mapping(net_dup))


# ---------------------------------------------------------------------------
# 2/3/4. MSB==Policy0, Policy2==Policy3, accepted/rejected injection values.
#    (Stated honestly: MSB/Policy0 are produced by the SAME call
#    [decisions=None], and whichever decisions dict is passed for
#    Policy2/Policy3 produces the same result for both by construction --
#    these are confirmatory regression checks of that design choice, not
#    independently-derived agreement.)
# ---------------------------------------------------------------------------
print("\n=== 2/3/4. MSB/Policy0 and Policy2/Policy3 injection equivalence ===")
seller_offers = {3: 2.0, 4: 2.3, 5: 0.0, 6: 2.1, 8: 1.9, 9: 2.2, 10: 2.0, 11: 1.6}
decisions = {3: True, 4: False, 5: True, 6: True, 8: False, 9: True, 10: True, 11: True}  # 4, 8 rejected

msb_injections = compute_physical_injections_kWh(seller_offers, None)
policy0_injections = compute_physical_injections_kWh(seller_offers, None)
check("MSB and Policy 0 physical injections are identical (same call, decisions=None)",
      msb_injections == policy0_injections)
check("MSB/Policy0 injections equal the full offers for every bus (no gating applied physically)",
      msb_injections == seller_offers)

policy2_injections = compute_physical_injections_kWh(seller_offers, decisions)
policy3_injections = compute_physical_injections_kWh(seller_offers, decisions)
check("Policy 2 and Policy 3 physical injections are identical for the same decisions",
      policy2_injections == policy3_injections)
for bus in seller_offers:
    if decisions[bus]:
        check(f"accepted bus {bus}: injection equals its full offer ({seller_offers[bus]})",
              policy2_injections[bus] == seller_offers[bus])
    else:
        check(f"rejected bus {bus}: injection is exactly 0.0", policy2_injections[bus] == 0.0)

check("Policy 2 injections differ from MSB's wherever a seller was rejected (sanity: gating actually did something)",
      policy2_injections != msb_injections)


# ---------------------------------------------------------------------------
# 5. WKA7 and all loads unchanged after dispatch.
# ---------------------------------------------------------------------------
print("\n=== 5. WKA7 and loads unchanged ===")
net_before = build_cigre_mv_baseline()
wka7_idx = net_before.sgen.index[net_before.sgen["bus"] == WKA7_BUS][0]
wka7_p_mw_before = float(net_before.sgen.at[wka7_idx, "p_mw"])
load_before = net_before.load["p_mw"].copy()

dispatched_net = build_dispatched_network(seller_offers, decisions)
wka7_p_mw_after = float(dispatched_net.sgen.at[wka7_idx, "p_mw"])
check("WKA7's sgen.p_mw is unchanged after dispatch", wka7_p_mw_after == wka7_p_mw_before,
      f"{wka7_p_mw_before} -> {wka7_p_mw_after}")
check("every load's p_mw is unchanged after dispatch",
      dispatched_net.load["p_mw"].equals(load_before))
check("WKA7's in_service flag is unchanged", bool(dispatched_net.sgen.at[wka7_idx, "in_service"]) ==
      bool(net_before.sgen.at[wka7_idx, "in_service"]))


# ---------------------------------------------------------------------------
# 6. Capacity, finiteness, and nonnegativity guards -- never clamp.
# ---------------------------------------------------------------------------
print("\n=== 6. Capacity/finiteness/nonnegativity guards ===")
small_net = build_cigre_mv_baseline()
small_mapping = resolve_sgen_mapping(small_net)
small_capacity = capture_rated_capacity_mw(small_net, small_mapping)

oversized_kWh = (small_capacity[3] * 1000.0) + 1000.0  # well above bus 3's rated capacity, converted to kWh
expect_value_error("apply_dispatch_to_network rejects an injection exceeding rated capacity (no clamping)",
                    lambda: apply_dispatch_to_network(small_net, {3: oversized_kWh}, small_mapping, small_capacity))
check("the oversized call did not mutate net.sgen before raising (no partial/silent write)",
      float(small_net.sgen.at[small_mapping[3], "p_mw"]) == small_capacity[3])

expect_value_error("apply_dispatch_to_network rejects NaN energy (via kwh_to_mw's own guard)",
                    lambda: apply_dispatch_to_network(build_cigre_mv_baseline(), {3: float("nan")},
                                                       small_mapping, small_capacity))
expect_value_error("apply_dispatch_to_network rejects negative energy",
                    lambda: apply_dispatch_to_network(build_cigre_mv_baseline(), {3: -5.0},
                                                       small_mapping, small_capacity))

# Exactly-at-capacity must be accepted (boundary, not an off-by-one rejection).
at_capacity_net = build_cigre_mv_baseline()
at_capacity_kWh = small_capacity[3] * 1000.0
apply_dispatch_to_network(at_capacity_net, {3: at_capacity_kWh}, small_mapping, small_capacity)
check("an injection exactly at rated capacity is accepted, not rejected",
      abs(float(at_capacity_net.sgen.at[small_mapping[3], "p_mw"]) - small_capacity[3]) < 1e-9)


# ---------------------------------------------------------------------------
# 7. Fresh network per scenario -- no leakage between consecutive scenarios.
# ---------------------------------------------------------------------------
print("\n=== 7. Fresh network per scenario (no dispatch leakage) ===")
net_a = build_dispatched_network({3: 2.0, 4: 0.0}, {3: True, 4: False})
net_a_bus3_before = float(net_a.sgen.at[mapping[3], "p_mw"])
net_b = build_dispatched_network({3: 10.0, 4: 10.0}, {3: True, 4: True})  # very different scenario
net_a_bus3_after = float(net_a.sgen.at[mapping[3], "p_mw"])
check("building a second scenario's network does not retroactively change the first network's dispatch",
      net_a_bus3_before == net_a_bus3_after, f"{net_a_bus3_before} -> {net_a_bus3_after}")
check("the two networks are genuinely distinct objects", net_a is not net_b)
check("bus 4's dispatch differs correctly between the two independent scenarios",
      float(net_a.sgen.at[mapping[4], "p_mw"]) != float(net_b.sgen.at[mapping[4], "p_mw"]))


# ---------------------------------------------------------------------------
# 8. J_V, loading, and loss units/calculations.
# ---------------------------------------------------------------------------
print("\n=== 8. J_V, loading, and loss calculations ===")
# Hand-verifiable J_V: two buses at 0.90 and 1.10 p.u. (band 0.95-1.05):
#   under-violation at 0.90: (0.95-0.90)^2 = 0.0025
#   over-violation  at 1.10: (1.10-1.05)^2 = 0.0025
#   a third bus at 1.00 (within band): 0 contribution
#   J_V = 0.0025 + 0.0025 + 0 = 0.005
hand_jv = voltage_violation_magnitude_jv([0.90, 1.10, 1.00], VM_PU_MIN, VM_PU_MAX)
check("J_V matches the hand-calculated value for a 3-bus example (0.005)",
      abs(hand_jv - 0.005) < 1e-12, str(hand_jv))
check("J_V is exactly 0 when every bus is within the band",
      voltage_violation_magnitude_jv([0.96, 1.0, 1.04], VM_PU_MIN, VM_PU_MAX) == 0.0)

bvb_net = build_cigre_mv_baseline()
bvb_result = run_power_flow(bvb_net)
check("total_losses_mw equals the independent power-balance check (ext_grid + sgen - load)",
      abs(bvb_result["total_losses_mw"] -
          (bvb_net.res_ext_grid["p_mw"].sum() + bvb_net.res_sgen["p_mw"].sum() - bvb_net.res_load["p_mw"].sum()))
      < 1e-9)
check("total_losses_kWh_per_hour is exactly total_losses_mw * 1000 (1-hour snapshot, kwh_to_mw's inverse)",
      abs(bvb_result["total_losses_kWh_per_hour"] - bvb_result["total_losses_mw"] * 1000.0) < 1e-9)
check("voltage_violation_magnitude_jv is present and non-negative in the real BVB result",
      bvb_result["voltage_violation_magnitude_jv"] >= 0.0)


# ---------------------------------------------------------------------------
# 9. Graceful recording of a failed power flow.
# ---------------------------------------------------------------------------
print("\n=== 9. Failed power flow ===")
failing_net = build_cigre_mv_baseline()
failing_net.ext_grid.at[0, "in_service"] = False  # removes the slack reference -- reliably fails to solve
failed_result = run_power_flow(failing_net)
check("a network with no slack bus reports converged=False", failed_result["converged"] is False)
check("a non-converged result has a non-empty error message", bool(failed_result["error"]))
check("a non-converged result has NO voltage/loading/J_V/loss fields (not fabricated nulls mixed in)",
      "vm_pu_min" not in failed_result and "voltage_violation_magnitude_jv" not in failed_result
      and "total_losses_mw" not in failed_result)
check("a non-converged result still has the always-present structural fields",
      all(k in failed_result for k in ("converged", "error", "n_bus", "n_line", "n_trafo", "n_load", "n_sgen", "vm_pu_limits")))


# ---------------------------------------------------------------------------
# 10. Backward compatibility of existing grid_simulation output fields.
# ---------------------------------------------------------------------------
print("\n=== 10. Backward compatibility ===")
pre_path = os.path.join(os.path.dirname(__file__), "..", "results", "grid_feeder_baseline_PRE_STAGE4B.json")
with open(pre_path) as f:
    pre_stage4b = json.load(f)
fresh_bvb_result = run_power_flow(build_cigre_mv_baseline())
pre_existing_keys = set(pre_stage4b.keys()) - {"pandapower_version", "network", "voltage_limit_assumption"}
for key in pre_existing_keys:
    check(f"pre-existing key '{key}' retains its exact prior value after the Stage 4b extension",
          fresh_bvb_result.get(key) == pre_stage4b[key],
          f"before={pre_stage4b[key]!r} after={fresh_bvb_result.get(key)!r}")
check("exactly 3 new keys were added (voltage_violation_magnitude_jv, total_losses_mw, total_losses_kWh_per_hour)",
      set(fresh_bvb_result.keys()) - set(pre_stage4b.keys()) ==
      {"voltage_violation_magnitude_jv", "total_losses_mw", "total_losses_kWh_per_hour"})


# ---------------------------------------------------------------------------
# 11. Aggregate sgen accounting invariant (regression guard for the
#     numerical-inconsistency audit): the total eligible-bus sgen.p_mw
#     difference between a no-gating dispatch and a gated dispatch must
#     equal exactly the sum of the REJECTED buses' offers converted to MW
#     -- no more, no less, and never attributable to WKA7 (which never
#     changes) or to any accepted bus (which must inject its full offer).
# ---------------------------------------------------------------------------
print("\n=== 11. Aggregate sgen accounting invariant ===")

acct_offers = {3: 2.0, 4: 2.1, 5: 2.0, 6: 2.1, 8: 1.5, 9: 2.0, 10: 2.1, 11: 1.7}
acct_decisions = {3: True, 4: False, 5: False, 6: True, 8: False, 9: False, 10: True, 11: False}

acct_mapping = resolve_sgen_mapping(build_cigre_mv_baseline())
nogating_net = build_dispatched_network(acct_offers, None)
gated_net = build_dispatched_network(acct_offers, acct_decisions)

sum_nogating_eligible_mw = sum(float(nogating_net.sgen.at[idx, "p_mw"]) for idx in acct_mapping.values())
sum_gated_eligible_mw = sum(float(gated_net.sgen.at[idx, "p_mw"]) for idx in acct_mapping.values())

accepted_sum_kWh = sum(v for b, v in acct_offers.items() if acct_decisions[b])
rejected_sum_kWh = sum(v for b, v in acct_offers.items() if not acct_decisions[b])

check("no-gating total eligible sgen.p_mw equals the full sum of ALL offers converted to MW",
      abs(sum_nogating_eligible_mw - (accepted_sum_kWh + rejected_sum_kWh) / 1000.0) < 1e-12,
      f"{sum_nogating_eligible_mw} vs {(accepted_sum_kWh + rejected_sum_kWh) / 1000.0}")
check("gated total eligible sgen.p_mw equals the sum of ACCEPTED offers only, converted to MW",
      abs(sum_gated_eligible_mw - accepted_sum_kWh / 1000.0) < 1e-12,
      f"{sum_gated_eligible_mw} vs {accepted_sum_kWh / 1000.0}")
check("the no-gating-minus-gated DELTA equals the sum of REJECTED offers converted to MW exactly",
      abs((sum_nogating_eligible_mw - sum_gated_eligible_mw) - rejected_sum_kWh / 1000.0) < 1e-12,
      f"delta={sum_nogating_eligible_mw - sum_gated_eligible_mw} vs expected={rejected_sum_kWh / 1000.0}")

wka7_idx_acct = nogating_net.sgen.index[nogating_net.sgen["bus"] == WKA7_BUS][0]
check("WKA7's contribution is identical in both dispatches, so it cannot be mistaken for part of the delta",
      float(nogating_net.sgen.at[wka7_idx_acct, "p_mw"]) == float(gated_net.sgen.at[wka7_idx_acct, "p_mw"]))

print(f"\n{_checks_run} checks run, all passed.")
