"""
Phase B: electrical network model for the grid-impact experiment.

Uses pandapower's built-in CIGRE MV benchmark network (CIGRE Task Force
C6.04.02), NOT the project's own "13-bus" prosumer spreadsheet -- that
spreadsheet contains only load/generation/price/wind-speed time series (19
sheets, inspected directly; none contain bus connectivity, line
resistance/reactance, transformer data, or voltage limits), so it cannot
define an electrical topology without inventing parameters. The CIGRE MV
network ships with real line R/X, transformer parameters, and a slack
(ext_grid) bus already defined by the benchmark's authors -- nothing here
is invented.

Voltage limits are NOT provided by pandapower's CIGRE MV network object
(no min_vm_pu/max_vm_pu columns on net.bus), so they must be set explicitly
as a stated assumption: +/-5% (0.95-1.05 p.u.), the conventional MV
steady-state operating band used in CIGRE/pandapower benchmark studies.
This is documented here rather than left implicit.
"""

from __future__ import annotations

import pandapower as pp
import pandapower.networks as pn

VM_PU_MIN = 0.95
VM_PU_MAX = 1.05


def build_cigre_mv_baseline(with_der: str = "pv_wind"):
    """Returns the unmodified CIGRE MV benchmark network, as published."""
    net = pn.create_cigre_network_mv(with_der=with_der)
    return net


def voltage_violation_magnitude_jv(vm_pu, vm_pu_min: float = VM_PU_MIN, vm_pu_max: float = VM_PU_MAX) -> float:
    """
    Continuous voltage-band violation magnitude, per
    P2P_ALLOCATION_MODEL_SPEC.md (Revision 4) Sec. 4:

        J_V = sum_bus [ max(vm_pu_min - v, 0)^2 + max(v - vm_pu_max, 0)^2 ]

    Unlike a violation COUNT, this is sensitive to HOW FAR outside the band
    a bus sits, and to small changes near the boundary -- needed because
    the eligible DER capacity in this benchmark is small enough (Stage 4
    plan Sec. 3) that a count alone may not move between scenarios even
    when the underlying dispatch genuinely changed. vm_pu: any
    array-like/Series of per-bus voltage magnitudes (p.u.).
    """
    under = [max(vm_pu_min - v, 0.0) ** 2 for v in vm_pu]
    over = [max(v - vm_pu_max, 0.0) ** 2 for v in vm_pu]
    return float(sum(under) + sum(over))


def run_power_flow(net) -> dict:
    """Runs AC power flow and reports convergence, voltage, and loading
    results plus violation counts against the documented +/-5% band. Raises
    nothing on non-convergence -- that is recorded as an explicit outcome,
    not silently swallowed.

    Extended additively (Stage 4b) with the continuous voltage-violation
    magnitude J_V and total active-power network losses. Every field that
    existed before this extension keeps its exact name and meaning; only
    new keys were added. Verified directly against pandapower 2.14.10's
    actual result tables before writing this (not assumed): line and
    transformer active losses are `res_line['pl_mw']` / `res_trafo['pl_mw']`,
    in MW, and `ext_grid_p_mw + sgen_p_mw - load_p_mw` equals
    `sum(res_line.pl_mw) + sum(res_trafo.pl_mw)` to floating-point
    precision on the unmodified benchmark -- an independent power-balance
    check that the loss fields mean what they're assumed to mean, not just
    that the field names look right.
    """
    try:
        pp.runpp(net, numba=False)
        converged = True
        error = None
    except Exception as exc:  # pandapower raises LoadflowNotConverged, etc.
        converged = False
        error = str(exc)

    result = {
        "converged": converged,
        "error": error,
        "n_bus": int(len(net.bus)),
        "n_line": int(len(net.line)),
        "n_trafo": int(len(net.trafo)),
        "n_load": int(len(net.load)),
        "n_sgen": int(len(net.sgen)) if "sgen" in net else 0,
        "vm_pu_limits": [VM_PU_MIN, VM_PU_MAX],
    }
    if not converged:
        # Every metric field below is explicitly absent (not a fabricated
        # zero/null placeholder mixed in with real fields) -- a caller
        # must check `converged` before reading any of them, and the
        # Stage 4b experiment layer records this scenario by its presence
        # in the output list, never by silent omission.
        return result

    vm_pu = net.res_bus["vm_pu"]
    line_loading = net.res_line["loading_percent"]
    trafo_loading = net.res_trafo["loading_percent"]

    under = vm_pu[vm_pu < VM_PU_MIN]
    over = vm_pu[vm_pu > VM_PU_MAX]

    total_losses_mw = float(net.res_line["pl_mw"].sum() + net.res_trafo["pl_mw"].sum())

    result.update({
        "vm_pu_min": float(vm_pu.min()), "vm_pu_max": float(vm_pu.max()), "vm_pu_mean": float(vm_pu.mean()),
        "voltage_violations_under": int(len(under)), "voltage_violations_over": int(len(over)),
        "worst_undervoltage_pu": float(under.min()) if len(under) else None,
        "worst_overvoltage_pu": float(over.max()) if len(over) else None,
        "line_loading_pct_min": float(line_loading.min()), "line_loading_pct_max": float(line_loading.max()),
        "line_loading_pct_mean": float(line_loading.mean()),
        "line_overload_count": int((line_loading > 100.0).sum()),
        "trafo_loading_pct_min": float(trafo_loading.min()), "trafo_loading_pct_max": float(trafo_loading.max()),
        "trafo_loading_pct_mean": float(trafo_loading.mean()),
        "trafo_overload_count": int((trafo_loading > 100.0).sum()),
        "total_load_mw": float(net.load["p_mw"].sum()),
        "total_sgen_mw": float(net.sgen["p_mw"].sum()) if "sgen" in net and len(net.sgen) else 0.0,
        # --- Stage 4b additions below this line; nothing above was changed ---
        "voltage_violation_magnitude_jv": voltage_violation_magnitude_jv(vm_pu, VM_PU_MIN, VM_PU_MAX),
        "total_losses_mw": total_losses_mw,
        # MW -> kWh for a 1-hour snapshot: the exact inverse of the
        # project's established kwh_to_mw(E_kWh, hours) = E_kWh/(hours*1000)
        # convention (src/p2p_allocation.py), inlined here rather than
        # imported, since grid_simulation.py has no other dependency on
        # the p2p_allocation module and this is a one-line arithmetic
        # inverse, not shared logic worth coupling the two files over.
        "total_losses_kWh_per_hour": total_losses_mw * 1.0 * 1000.0,
    })
    return result
