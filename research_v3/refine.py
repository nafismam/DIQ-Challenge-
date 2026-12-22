"""Refinement after the initial deletion and feature experiments."""
import numpy as np
import pandas as pd
from research_v2.candidates import COMPACT, resolve_ties
from research_v3.methods import local_estimates
from src.cleaning import (DEST, FLIGHT, MILES, ORIGIN, TARGET, WEATHER, broken_target,
                          reconstruct, repair_target)


def copy_weather(raw, frame):
    """Distinguish a missing wind observation from a measured zero.

    V1 skipped a donor's null reading. Only restore it where all intact siblings
    lack that reading and the recipient had a whole zeroed weather block.
    """
    fixed = frame.copy()
    intact = raw.dep_pressure_mb.gt(0) & raw.arrival_latitude.ne(0)
    donors = raw[intact & raw.duplicated(FLIGHT, keep=False)]
    for col in ["dep_wind_direction_deg", "dep_wind_speed_mph", "dep_wind_gust_mph"]:
        counts = donors.groupby(FLIGHT)[col].count()
        missing = counts.index[counts.eq(0)]
        damaged = raw.dep_pressure_mb.eq(0) & pd.MultiIndex.from_frame(raw[FLIGHT]).isin(missing)
        fixed.loc[damaged, col] = np.nan
    return fixed


def cap_extremes(table, bad, strength):
    """Sensitivity analysis. Bound extreme labels, which may include genuine delays."""
    # Compare each flight with distinct flights to the same destination.
    # Convert median absolute deviation into an approximate standard deviation.
    donors = table.loc[~bad].drop_duplicates(FLIGHT)
    groups = donors.groupby(DEST)[TARGET]
    center = groups.median()
    errors = (donors[TARGET] - donors[DEST].map(center)).abs()
    scale = errors.groupby(donors[DEST]).median() * 1.4826
    # Sparse airports do not support reliable thresholds. A distance-based floor
    # also avoids narrow limits at destinations with little variation.
    typical = table[DEST].map(center)
    spread = np.maximum(table[DEST].map(scale), 4 + table[MILES] * 0.006)
    limit = (strength * spread).round()
    eligible = (table[DEST].map(groups.size()).ge(20) & ~bad
                & table[DEST].ne("Unknown") & ~table.duplicated(FLIGHT, keep=False))
    result = table.copy()
    capped = table[TARGET].clip(lower=(typical-limit).clip(lower=1), upper=typical+limit)
    result.loc[eligible, TARGET] = capped.loc[eligible].round()
    return result


def preparations(raw):
    restored = reconstruct(raw)
    bad = broken_target(restored)
    base = repair_target(restored, "median")
    tied, _ = resolve_ties(base)
    compact = tied.drop(columns=COMPACT)
    local = local_estimates(tied, bad)
    fixed = copy_weather(raw, local)
    return base, tied, compact, local, fixed, bad


def experiments(raw, trial):
    base, tied, compact, local, fixed, bad = preparations(raw)
    if trial == "refine":
        # A fixed menu makes clear which hypothesis is under test.
        small = fixed.drop(columns=COMPACT)
        wind = ["dep_wind_direction_deg", "dep_wind_speed_mph"]
        core = ["dep_temperature_f", *wind]
        drop_other = [col for col in WEATHER if col not in core]
        without_time = ["flight_month", "planned_departure_hour"]
        return {
            "Compact weather estimate": local.drop(columns=COMPACT),
            "Wind repair": small,
            "Weather only time proxy": small.drop(columns=without_time),
            "Three weather fields": small.drop(columns=drop_other),
            "No precip or gust": small.drop(columns=["dep_precipitation_in", "dep_wind_gust_mph"]),
            "No exact schedule": fixed.drop(columns=["planned_departure_hhmm", "planned_arrival_hhmm",
                                                    "flight_day", "flight_number", "aircraft_registration"]),
            "Retain carrier": fixed.drop(columns=[c for c in COMPACT if c not in ["airline_code"]]),
            "Full wind repair": fixed,
            "Full cap 2": cap_extremes(fixed, bad, 2),
            "Compact cap 3": cap_extremes(fixed, bad, 3).drop(columns=COMPACT),
            "Compact cap 2": cap_extremes(fixed, bad, 2).drop(columns=COMPACT),
            "Compact cap 1.5": cap_extremes(fixed, bad, 1.5).drop(columns=COMPACT),
        }
    if trial == "smooth":
        from research_v3.smoothing import smooth
        # Run the tree ensemble only inside the training fold. Removing details
        # too early would make it impossible to identify repeated flights.
        light = smooth(local, bad, 0.35)
        strong = smooth(local, bad, 0.75)
        return {
            "Light full": light,
            "Light compact": light.drop(columns=COMPACT),
            "Strong full": strong,
            "Strong compact": strong.drop(columns=COMPACT),
            "Strong no month": strong.drop(columns=COMPACT + ["flight_month"]),
            "Cap without wind": cap_extremes(local, bad, 1.5).drop(columns=COMPACT),
        }
    if trial == "final":
        from research_v3.smoothing import smooth
        light = smooth(local, bad, 0.35)
        return {
            "V1": base,
            "V2 compact": compact,
            "Compact weather estimate": local.drop(columns=COMPACT),
            "No precip or gust": fixed.drop(columns=COMPACT + ["dep_precipitation_in", "dep_wind_gust_mph"]),
            "Compact cap 1.5": cap_extremes(fixed, bad, 1.5).drop(columns=COMPACT),
            "Light full": light,
            "Light compact": light.drop(columns=COMPACT),
        }
    raise ValueError(f"Unknown experiment {trial}")
