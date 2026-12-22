"""Candidate tables for the frozen LightGBM model. No auxiliary model required."""
from pathlib import Path
from hashlib import sha256
import argparse

import pandas as pd

from src.cleaning import (DEST, FLIGHT, GEO, MILES, NAME, ORIGIN, TARGET, WEATHER,
                          reconstruct, repair_target, validate)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/v2"
SCHEDULE = ["flight_day", "flight_number", "planned_departure_hhmm",
            "planned_arrival_hhmm", "aircraft_registration"]
PLANE = ["aircraft_build_year", "aircraft_maker", "aircraft_category",
         "engine_type", "aircraft_model", "seat_capacity", "engine_count"]
COMPACT = SCHEDULE + PLANE + ["airline", "airline_code"]
DROPS = {"v1": [], "ties": [], "balanced": SCHEDULE, "compact": COMPACT,
         "no_miles": [MILES]}


def choose(row, pool, field):
    """Call only with donors matching mileage and the visible endpoint."""
    if pool[field].nunique() < 2:
        return None
    carrier = pool[pool.airline_code.eq(row.airline_code)]
    if len(carrier) >= 4 and carrier[field].nunique() == 1:
        return carrier[field].iloc[0], "carrier", len(carrier)
    number = carrier[carrier.flight_number.eq(row.flight_number)]
    if number[field].nunique() == 1:
        return number[field].iloc[0], "carrier + flight number", len(number)
    return None


def resolve_ties(frame):
    """Resolve ambiguous pairs without using durations or feeding guesses back."""
    fixed = frame.copy()
    donors = frame.loc[frame[ORIGIN].notna() & frame[DEST].ne("Unknown")].drop_duplicates(FLIGHT)
    log = []
    for key, field in [(ORIGIN, DEST), (DEST, ORIGIN)]:
        missing = frame[field].isna() | frame[field].eq("Unknown")
        for idx, row in frame.loc[missing].iterrows():
            pool = donors[donors[key].eq(row[key]) & donors[MILES].eq(row[MILES])]
            choice = choose(row, pool, field)
            if choice is None:
                continue
            airport, rule, support = choice
            fixed.at[idx, field] = airport
            log.append((row.ID, field, airport, rule, support))
            if field == DEST:
                same = pool.loc[pool[field].eq(airport)]
                for col in [NAME] + GEO:
                    if same[col].nunique() == 1:
                        fixed.at[idx, col] = same[col].dropna().iloc[0]
    return fixed, pd.DataFrame(log, columns=["ID", "field", "estimate", "rule", "donors"])


def tables(raw):
    base = repair_target(reconstruct(raw), "median")
    tied, log = resolve_ties(base)
    outputs = {}
    for key, drop in DROPS.items():
        source = base if key in ("v1", "no_miles") else tied
        outputs[key] = source.drop(columns=drop)
        validate(raw.drop(columns=drop), outputs[key])
    return outputs, log


def export(name):
    raw = pd.read_csv(ROOT / "data/raw/train.csv")
    outputs, log = tables(raw)
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "cleaned_train.csv"
    outputs[name].to_csv(file, index=False, lineterminator="\n", encoding="utf-8")
    check = pd.read_csv(file)
    validate(raw.drop(columns=DROPS[name]), check)
    pd.testing.assert_frame_equal(check, outputs[name])
    if name not in ("v1", "no_miles"):
        log.to_csv(folder / "airport_estimates.csv", index=False)
    print(name, check.shape, sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=DROPS)
    export(parser.parse_args().name)
