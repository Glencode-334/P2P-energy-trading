"""
Loaders for the two public datasets used to replicate the paper's experiments.

Consumer side:
    GECAD/ISEP (IEEE PES-ISS) "Private Home" power-quality logger exports.
    Single-family households in Portugal, 5-minute sampling.
    Source: https://site.ieee.org/pes-iss/data-sets/

Prosumer side:
    "Energy consumption and renewable generation data of 5 aggregators"
    (Almeida, 2021) - a 13-bus MV distribution network with 15 houses,
    7 office buildings, a shopping mall, a hospital, a fire station,
    wind/PV generation and EV charging. 15-minute sampling.
    Source: https://zenodo.org/record/4399670

NOTE: the paper attributes the prosumer dataset to "a 13-bus distribution
network ... in the BISITE laboratory in Salamanca, Spain". We could not find
a public BISITE-branded dataset; the Almeida (2021) 13-bus dataset matches
every quantitative detail given in the paper (13-bus MV network, 15 houses,
7 office buildings, 15-minute sampling) and is used here as the real-data
stand-in. This is a documented substitution, not a guess.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

CONSUMER_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "consumer")
PROSUMER_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "prosumer", "prosumer_13bus.xlsx")

HOME_FILES = {
    1: "home1.xls",
    2: "home2.xls",
    3: "home3.xls",
    4: "home4.xls",
    5: "home5.xlsx",
    7: "home7.xlsx",
    8: "home8.xlsx",
    9: "home9.xlsx",
}


# ---------------------------------------------------------------------------
# Consumer side
# ---------------------------------------------------------------------------

def _find_header_row(raw: pd.DataFrame) -> int:
    for i in range(min(15, len(raw))):
        row = raw.iloc[i]
        if str(row.iloc[0]).strip() == "Date" and str(row.iloc[1]).strip() == "Time":
            return i
    raise ValueError("Could not find 'Date'/'Time' header row in sheet")


def load_home_trend(path: str) -> pd.DataFrame:
    """Parse a GECAD Chauvin-Arnoux 'Trend' sheet into a tidy dataframe."""
    raw = pd.read_excel(path, sheet_name="Trend", header=None)
    hdr_idx = _find_header_row(raw)
    columns = [str(c).strip() for c in raw.iloc[hdr_idx].tolist()]

    data = raw.iloc[hdr_idx + 2:].reset_index(drop=True)  # skip header + units row
    data.columns = columns
    data = data.dropna(subset=["Date", "Time"]).reset_index(drop=True)

    date_str = data["Date"].astype(str).str.split(" ").str[0]
    time_str = data["Time"].astype(str)
    timestamp = pd.to_datetime(date_str + " " + time_str, dayfirst=True, errors="coerce")
    data["timestamp"] = timestamp
    data = data.dropna(subset=["timestamp"]).reset_index(drop=True)
    return data


def extract_current_power(data: pd.DataFrame) -> tuple[pd.Series, pd.Series, str]:
    """Return (current_A, power_W, phase_type) from a parsed Trend dataframe."""
    cols = set(data.columns)
    if {"A1 RMS", "A2 RMS", "A3 RMS"}.issubset(cols):
        current = data[["A1 RMS", "A2 RMS", "A3 RMS"]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        power = pd.to_numeric(data.get("W Total"), errors="coerce")
        phase = "three-phase"
    else:
        current = pd.to_numeric(data["A1 RMS"], errors="coerce")
        power = pd.to_numeric(data.get("W1"), errors="coerce")
        phase = "single-phase"
    return current, power, phase


def daily_voltage_sag(data: pd.DataFrame) -> pd.Series:
    """
    Daily voltage sag at the household's connection point, in volts: the
    day's median RMS voltage minus the 1st percentile of the logger's
    per-interval minimum RMS voltage (`Vn RMS MIN`). Three-phase homes are
    averaged across phases, the same convention as extract_current_power.

    This is a measured grid-quality quantity that the reputation score does
    not use as an input (the score sees current and energy only), which is
    why it can serve as an independent target for weight learning. Within
    every one of the 8 homes, 5-minute voltage falls as the home's own
    current rises (correlation -0.16 to -0.45), so the sag carries the
    household's own contribution -- alongside upstream network effects the
    household does not control. The 1st percentile rather than the minimum
    keeps a single upstream transient from defining the whole day.
    """
    phases = [p for p in ("1", "2", "3") if f"V{p} RMS" in data.columns]
    v_rms = data[[f"V{p} RMS" for p in phases]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    min_cols = [f"V{p} RMS MIN" for p in phases if f"V{p} RMS MIN" in data.columns]
    v_min = data[min_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    frame = pd.DataFrame({"date": data["timestamp"].dt.date, "v_rms": v_rms, "v_min": v_min}).dropna()
    by_day = frame.groupby("date")
    return (by_day["v_rms"].median() - by_day["v_min"].quantile(0.01)).rename("voltage_sag_V")


def extract_phase_voltage_current(data: pd.DataFrame) -> pd.DataFrame:
    """Per-phase RMS voltage and current per logged interval: columns
    timestamp, phase ("1"/"2"/"3"), v, i. Kept per phase (not averaged)
    because network-impedance estimation (src/network_position.py) needs a
    phase's own voltage response to that phase's own current."""
    frames = []
    for p in ("1", "2", "3"):
        if f"V{p} RMS" in data.columns and f"A{p} RMS" in data.columns:
            frames.append(pd.DataFrame({
                "timestamp": data["timestamp"], "phase": p,
                "v": pd.to_numeric(data[f"V{p} RMS"], errors="coerce"),
                "i": pd.to_numeric(data[f"A{p} RMS"], errors="coerce"),
            }))
    return pd.concat(frames, ignore_index=True).dropna()


@dataclass
class ConsumerProfile:
    home_id: int
    phase: str
    daily: pd.DataFrame  # index=date, columns=[peak_current_A, mean_power_W, daily_energy_kWh, voltage_sag_V]
    samples: pd.DataFrame  # raw timestamp/current/power series
    phase_vi: pd.DataFrame | None = None  # per-phase timestamp/phase/v/i, see extract_phase_voltage_current


def load_consumer_profile(home_id: int, data_dir: str = CONSUMER_DIR) -> ConsumerProfile:
    path = os.path.join(data_dir, HOME_FILES[home_id])
    data = load_home_trend(path)
    current, power, phase = extract_current_power(data)

    samples = pd.DataFrame({
        "timestamp": data["timestamp"],
        "current_A": current,
        "power_W": power,
    }).dropna()

    samples["date"] = samples["timestamp"].dt.date
    daily = samples.groupby("date").agg(
        peak_current_A=("current_A", "max"),
        mean_power_W=("power_W", "mean"),
        n_samples=("current_A", "size"),
    )
    # 5-min samples span the whole day -> mean power * 24h approximates daily energy
    daily["daily_energy_kWh"] = daily["mean_power_W"] * 24.0 / 1000.0
    # drop partial first/last days (logger start/stop mid-day)
    daily = daily[daily["n_samples"] >= daily["n_samples"].median() * 0.9]
    # left join: adds one column, never adds, drops or reorders a day
    daily = daily.join(daily_voltage_sag(data))

    return ConsumerProfile(home_id=home_id, phase=phase, daily=daily, samples=samples,
                           phase_vi=extract_phase_voltage_current(data))


def load_all_consumer_profiles(data_dir: str = CONSUMER_DIR) -> dict[int, ConsumerProfile]:
    return {home_id: load_consumer_profile(home_id, data_dir) for home_id in HOME_FILES}


# ---------------------------------------------------------------------------
# Prosumer side (13-bus network)
# ---------------------------------------------------------------------------

def _dedupe_names(names: list[str]) -> list[str]:
    """Append an occurrence suffix to any name that repeats (e.g. 7x 'Office
    Building' -> 'Office Building 1'..'Office Building 7'), so every column
    and every bus-map entry stays distinct."""
    from collections import Counter
    counts = Counter(names)
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if counts[n] > 1:
            seen[n] = seen.get(n, 0) + 1
            out.append(f"{n} {seen[n]}")
        else:
            out.append(n)
    return out


def _parse_timeseries_block(raw: pd.DataFrame, name_row: int, id_row: int, bus_row: int,
                             header_row: int, data_start_row: int, day_col: int, time_col: int,
                             value_start_col: int, value_end_col: int) -> tuple[pd.DataFrame, dict]:
    raw_names = [str(n).replace("\n", " ").strip() for n in raw.iloc[name_row, value_start_col:value_end_col].tolist()]
    names = _dedupe_names(raw_names)
    buses = raw.iloc[bus_row, value_start_col:value_end_col].tolist()

    data = raw.iloc[data_start_row:].reset_index(drop=True)
    days = pd.to_datetime(data[day_col], errors="coerce").ffill()
    times = data[time_col].astype(str)

    date_str = days.dt.strftime("%Y-%m-%d")
    timestamp = pd.to_datetime(date_str + " " + times, errors="coerce")

    values = data.iloc[:, value_start_col:value_end_col].apply(pd.to_numeric, errors="coerce")
    values.columns = names
    values.insert(0, "timestamp", timestamp)
    values = values.dropna(subset=["timestamp"]).reset_index(drop=True)

    bus_map = {n: (int(b) if pd.notna(b) else None) for n, b in zip(names, buses)}
    return values, bus_map


def load_loads(path: str = PROSUMER_PATH) -> tuple[pd.DataFrame, dict]:
    """Shopping mall / hospital / fire station / 15 houses / 7 offices, in MW."""
    raw = pd.read_excel(path, sheet_name="PloadCorrect", header=None)
    return _parse_timeseries_block(
        raw, name_row=0, id_row=1, bus_row=2, header_row=3, data_start_row=4,
        day_col=0, time_col=1, value_start_col=2, value_end_col=27,
    )


def load_generation(path: str = PROSUMER_PATH) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """21 generators (substation/wind/PV/fictitious/cap-banks), in MW, plus aggregate columns."""
    raw = pd.read_excel(path, sheet_name="GenerationCorrect", header=None)
    gen, bus_map = _parse_timeseries_block(
        raw, name_row=2, id_row=0, bus_row=1, header_row=3, data_start_row=4,
        day_col=1, time_col=2, value_start_col=3, value_end_col=24,
    )
    # aggregate columns (Wind Farms Total, PV Total, Houses Roofs PV, Buildings Roofs PV, Total)
    agg_names = [str(n).replace("\n", " ").strip() for n in raw.iloc[2, 26:31].tolist()]
    agg = raw.iloc[4:, 26:31].reset_index(drop=True).apply(pd.to_numeric, errors="coerce")
    agg.columns = agg_names
    agg = agg.iloc[: len(gen)]
    agg.insert(0, "timestamp", gen["timestamp"])
    return gen, bus_map, agg


@dataclass
class ProsumerNetwork:
    loads: pd.DataFrame        # timestamp + MW per load (houses/offices/mall/hospital/fire)
    load_bus: dict             # load name -> bus id
    generation: pd.DataFrame   # timestamp + MW per generator
    gen_bus: dict              # generator name -> bus id
    aggregates: pd.DataFrame   # timestamp + aggregate PV/wind totals


def load_prosumer_network(path: str = PROSUMER_PATH) -> ProsumerNetwork:
    loads, load_bus = load_loads(path)
    generation, gen_bus, aggregates = load_generation(path)
    return ProsumerNetwork(loads=loads, load_bus=load_bus, generation=generation,
                            gen_bus=gen_bus, aggregates=aggregates)


def load_house_unit_counts(path: str = PROSUMER_PATH) -> dict:
    """
    The 'House N' load columns in PloadCorrect are not single prosumers --
    they are whole neighbourhood clusters (the paper itself calls them
    "house complexes"). The Pload_Houses2 sheet has a 'Number of individual
    houses' row per cluster (ranging ~56-117). We use it to scale cluster
    load/generation down to a single representative household, since Eq. 6-10
    are written for one prosumer's export/import, not an aggregate of ~100.
    """
    raw = pd.read_excel(path, sheet_name="Pload_Houses2", header=None)
    names = [str(n).strip() for n in raw.iloc[0, 5:20].tolist()]
    counts = raw.iloc[3, 5:20].tolist()
    return {n: int(c) for n, c in zip(names, counts)}


def build_house_complex_profiles(net: ProsumerNetwork) -> pd.DataFrame:
    """
    Build a per-bus "prosumer" time series by matching house/office loads to
    co-located PV generators (same bus). Returns a long dataframe with columns:
    timestamp, bus, load_MW, pv_MW, net_export_MW (pv - load).

    This bus-level aggregation is the documented stand-in for "distance to the
    LV transformer" used in Eq. 6 (momentum): we use the bus's topological
    index as the distance proxy `d`, since the dataset has no physical line
    length field. See README for the limitation and how to replace it with a
    real distance once line-length data is available.
    """
    house_cols = [c for c in net.loads.columns if c.startswith("House") or "Office" in c or "Officce" in c]

    # Identify PV generator columns by bus (generator "name" here is its type,
    # from the Generator Type row; substation/wind/fictitious/cap-bank columns
    # are excluded).
    pv_gen_cols = [c for c in net.generation.columns if c == "PV" or c.startswith("PV ")]

    unit_counts = load_house_unit_counts()

    load_long = net.loads.melt(id_vars="timestamp", value_vars=house_cols,
                                var_name="load_name", value_name="load_MW")
    load_long["bus"] = load_long["load_name"].map(net.load_bus)
    # Office buildings (and any load without a house-count entry) count as
    # one representative unit each.
    load_long["units"] = load_long["load_name"].map(unit_counts).fillna(1).astype(int)

    gen_long = net.generation.melt(id_vars="timestamp", value_vars=pv_gen_cols,
                                    var_name="gen_name", value_name="pv_MW")
    gen_long["bus"] = gen_long["gen_name"].map(net.gen_bus)

    load_by_bus = load_long.groupby(["timestamp", "bus"], as_index=False).agg(
        load_MW=("load_MW", "sum"), units=("units", "sum"))
    pv_by_bus = gen_long.groupby(["timestamp", "bus"], as_index=False)["pv_MW"].sum()

    merged = pd.merge(load_by_bus, pv_by_bus, on=["timestamp", "bus"], how="left")
    merged["pv_MW"] = merged["pv_MW"].fillna(0.0)
    merged["net_export_MW"] = merged["pv_MW"] - merged["load_MW"]

    # Representative single-prosumer view: cluster totals divided by the
    # number of individual houses/buildings sharing that bus.
    merged["load_MW_per_unit"] = merged["load_MW"] / merged["units"]
    merged["pv_MW_per_unit"] = merged["pv_MW"] / merged["units"]
    merged["net_export_MW_per_unit"] = merged["pv_MW_per_unit"] - merged["load_MW_per_unit"]

    return merged.sort_values(["bus", "timestamp"]).reset_index(drop=True)
