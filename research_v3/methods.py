"""Small, named experiments. Each one starts with original rows from one training fold."""
from pathlib import Path

import numpy as np
import pandas as pd

from research_v2.candidates import COMPACT, resolve_ties
from src.cleaning import (DEST, FLIGHT, MILES, ORIGIN, TARGET, WEATHER,
                          broken_target, reconstruct, repair_target, validate)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/v3"


def one_per_flight(frame, raw):
    """Keep the original ID of an intact copy when multiple rows describe one flight."""
    # When possible, prefer the row with both weather and airport data recorded.
    incomplete = raw.arrival_latitude.eq(0) | raw.dep_pressure_mb.eq(0)
    order = incomplete.loc[frame.index].sort_values(kind="stable").index
    kept = frame.loc[order].drop_duplicates(FLIGHT).index
    return frame.loc[frame.index.isin(kept)]


def local_estimates(frame, bad):
    """Adjust a destination median towards comparable flights under similar conditions."""
    # Never let a flagged label or extra copy vote on its own replacement.
    donors = frame.loc[~bad].drop_duplicates(FLIGHT)
    output = frame.copy()
    for i, row in frame.loc[bad].iterrows():
        same = donors[donors[DEST].eq(row[DEST])]
        if len(same) < 4:
            continue
        # Similar temperature and wind get more weight. A prior of five typical
        # flights prevents a single unusual neighbor from dominating the estimate.
        temp = (same.dep_temperature_f - row.dep_temperature_f) / 10
        wind = (same.dep_wind_speed_mph - row.dep_wind_speed_mph) / 6
        weights = np.exp(-0.5 * (temp ** 2 + wind ** 2)).fillna(0)
        weights *= np.where(same[ORIGIN].eq(row[ORIGIN]), 1.5, 1)
        typical = same[TARGET].median()
        estimate = (5 * typical + (weights * same[TARGET]).sum()) / (5 + weights.sum())
        output.at[i, TARGET] = np.rint(estimate)
    return output


def screen(raw):
    """Change one decision at a time, then combine the most relevant decisions."""
    restored = reconstruct(raw)
    bad = broken_target(restored)
    base = repair_target(restored, "median")
    tied, _ = resolve_ties(base)
    compact = tied.drop(columns=COMPACT)
    local = local_estimates(tied, bad)
    single = one_per_flight(tied, raw)
    return {
        "V1": base,
        "V2 ties": tied,
        "V2 compact": compact,
        "V1 remove flagged": base.loc[~bad],
        "Remove flagged": tied.loc[~bad],
        "One per flight": single,
        "Remove both": single.loc[~bad.loc[single.index]],
        "Compact remove flagged": compact.loc[~bad],
        "Compact one per flight": single.drop(columns=COMPACT),
        "Weather estimate": local,
        "Compact weather estimate": local.drop(columns=COMPACT),
        "No weather": tied.drop(columns=WEATHER),
        "No calendar": tied.drop(columns=["flight_month", "flight_day"]),
        "Compact no month": compact.drop(columns="flight_month"),
    }


def check_table(raw, table):
    """Retained records must preserve row identity and the original column order."""
    if not table.index.isin(raw.index).all() or not table.index.is_monotonic_increasing:
        raise ValueError("Unexpected rows or order")
    reference = raw.loc[table.index, raw.columns.isin(table.columns)]
    validate(reference, table)
    if table[TARGET].le(0).any():
        raise ValueError("Nonpositive duration")
