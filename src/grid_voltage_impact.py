"""
Physical voltage impact of each prosumer bus of the 13-bus (simulated scenario) dataset, by AC power flow -- the
independent target for prosumer weight learning.

The prosumer score (reputation.py / reputation_v2.py) sees each bus's
export, import and a momentum term E_E x d whose distance d is only a
topological-index proxy. Its previous weight-learning target
(weight_optimizer.prosumer_stress_components) was a reshaping of those same
inputs. This module instead measures what the export/import actually does to
voltage on a network with benchmark line impedances:

  1. Network: pandapower's CIGRE MV benchmark (src.grid_simulation), with no
     benchmark DER (with_der=False) and its published loads kept as the
     background operating point.
  2. Each of the five house-complex buses of the 13-bus dataset
     (3, 7, 8, 10, 11) is placed on the CIGRE bus with the same index -- a
     stated mapping assumption: the dataset gives no line impedances, and the
     CIGRE feeder is the project's existing source of benchmark R/X (see
     grid_simulation.py). Its aggregate net injection (PV minus load,
     data_loader.build_house_complex_profiles) is applied as a load element
     with p_mw = -net_export (negative load = net generation), q = 0.
  3. For every 15-minute interval, power flow is solved with all five
     injections, then once per bus with that bus's injection set to zero.
     The difference in that bus's own voltage is its self-induced voltage
     change: positive when exporting (voltage rise), negative when importing
     (voltage sag).
  4. Per bus-day, two stress components, mirroring the two components of
     the old proxy: the day's largest self-induced voltage rise (export;
     over-momentum) and largest self-induced sag (import; import deficit),
     each 0 if it never occurs that day. Both are divided by the bus's house
     count -- the impact of one representative household (a linearization;
     the injections are small relative to the feeder), matching how the
     score itself is computed per household rather than per cluster.

DATA CAVEAT (checked directly, must travel with any result built on this):
in the 13-bus dataset the PV series is identical at every bus at every
timestamp, and the house load profiles repeat almost exactly on weekdays.
Day-to-day variation therefore comes from one shared PV curve, and
between-bus variation comes from load scale and network position only.
"""

from __future__ import annotations

import pandapower as pp
import pandas as pd

from src.grid_simulation import build_cigre_mv_baseline

HOUSE_BUSES = [3, 7, 8, 10, 11]


def build_feeder_with_injections(buses: list[int] = HOUSE_BUSES):
    """CIGRE MV (no benchmark DER) plus one zero-valued load element per house bus.
    Returns (net, {bus: load_index})."""
    net = build_cigre_mv_baseline(with_der=False)
    missing = [b for b in buses if b not in net.bus.index]
    if missing:
        raise ValueError(f"house buses {missing} do not exist on the CIGRE MV network")
    idx = {b: pp.create_load(net, bus=b, p_mw=0.0, q_mvar=0.0, name=f"house_complex_bus_{b}") for b in buses}
    return net, idx


def self_induced_voltage_change(net, load_idx: dict[int, int], net_export_mw: dict[int, float]) -> dict[int, float]:
    """For one snapshot: each bus's own voltage (p.u.) with all injections,
    minus its voltage with only its own injection removed."""
    for b, i in load_idx.items():
        net.load.at[i, "p_mw"] = -net_export_mw[b]
    pp.runpp(net, numba=False)
    v_all = net.res_bus["vm_pu"].copy()

    out = {}
    for b, i in load_idx.items():
        net.load.at[i, "p_mw"] = 0.0
        pp.runpp(net, numba=False, init="results")
        out[b] = float(v_all[b] - net.res_bus.at[b, "vm_pu"])
        net.load.at[i, "p_mw"] = -net_export_mw[b]
    return out


def interval_voltage_changes(profiles: pd.DataFrame, buses: list[int] = HOUSE_BUSES) -> pd.DataFrame:
    """
    profiles: output of data_loader.build_house_complex_profiles (needs
    timestamp, bus, net_export_MW). The expensive step: 1 + len(buses) power
    flows per interval. Returns one row per (timestamp, bus) with dv_pu, the
    self-induced voltage change (positive = rise).
    """
    prof = profiles[profiles["bus"].isin(buses)]
    wide = prof.pivot(index="timestamp", columns="bus", values="net_export_MW")
    if wide.isna().any().any():
        raise ValueError("missing net_export_MW for some (timestamp, bus) pairs")

    net, load_idx = build_feeder_with_injections(buses)
    rows = []
    for ts, injections in wide.iterrows():
        dv = self_induced_voltage_change(net, load_idx, injections.to_dict())
        for b, v in dv.items():
            rows.append({"timestamp": ts, "bus": b, "dv_pu": v})
    return pd.DataFrame(rows)


def daily_voltage_impact(per_interval: pd.DataFrame, units_by_bus: dict[int, int]) -> pd.DataFrame:
    """One row per (bus, date): the day's largest rise and largest sag, both
    as positive p.u. magnitudes (0 if that direction never occurs), for the
    whole cluster and per representative household (the *_per_household_pu
    columns are the weight-learning target components)."""
    df = per_interval.assign(date=per_interval["timestamp"].dt.date,
                             rise=per_interval["dv_pu"].clip(lower=0),
                             sag=(-per_interval["dv_pu"]).clip(lower=0))
    out = df.groupby(["bus", "date"], as_index=False).agg(max_rise_pu=("rise", "max"), max_sag_pu=("sag", "max"))
    units = out["bus"].map(units_by_bus)
    if units.isna().any():
        raise ValueError("missing house count for some bus")
    out["rise_per_household_pu"] = out["max_rise_pu"] / units
    out["sag_per_household_pu"] = out["max_sag_pu"] / units
    return out
