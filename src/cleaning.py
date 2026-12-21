"""Flight repairs learned only from the dataframe supplied by the caller."""
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ORIGIN = "departure_airport"
DEST = "arrival_airport"
NAME = "arrival_airport_name"
MILES = "route_miles"
TARGET = "airborne_minutes"
LAT, LON, ELEV = "arrival_latitude", "arrival_longitude", "arrival_elevation_ft"
ZONE = "arrival_timezone"
GEO = [LAT, LON, ELEV, "arrival_utc_offset", "arrival_dst_rule", ZONE]
WEATHER = ["dep_temperature_f", "dep_dewpoint_f", "dep_humidity_pct",
           "dep_wind_direction_deg", "dep_wind_speed_mph", "dep_wind_gust_mph",
           "dep_precipitation_in", "dep_pressure_mb", "dep_visibility_mi"]
FLIGHT = ["flight_month", "flight_day", "airline_code", "flight_number",
          "planned_departure_hhmm", "planned_arrival_hhmm", "aircraft_registration"]
SHIFT = 706  # observed absolute difference for partially masked destinations


def code(value):
    """Manual rules for spaces, punctuation, casing and one doubled letter."""
    if pd.isna(value) or value == "Unknown":
        return value
    letters = re.sub("[^A-Za-z]", "", value).upper()
    if len(letters) == 4:
        letters = re.sub(r"(.)\1", r"\1", letters, count=1)
    return letters if len(letters) == 3 else value


def normalize(raw):
    df = raw.copy()
    for col in [ORIGIN, DEST]:
        df[col] = df[col].map(code)
    df[NAME] = df[NAME].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def consensus(rows, keys, field):
    """Only keep keys with exactly one distinct recorded answer."""
    groups = rows.groupby(keys)[field]
    return groups.first()[groups.nunique() == 1].to_dict()


def same_flight(df):
    # Repeated flights with a zeroed weather or geography block often have
    # a +/-20 minute label shift. Require agreement among intact siblings.
    intact = df[LAT].ne(0) & df.dep_pressure_mb.gt(0)
    repeated = df.duplicated(FLIGHT, keep=False)
    for block, cols in [(df.dep_pressure_mb.eq(0), WEATHER), (~intact, [TARGET])]:
        if not (block & repeated).any():
            continue
        donors = df.loc[intact & repeated]
        for col in cols:
            values = consensus(donors, FLIGHT, col)
            index = df.index[block & repeated]
            candidates = pd.Series([values.get(k) for k in df.loc[index, FLIGHT]
                                    .itertuples(index=False, name=None)], index=index, dtype=float)
            ok = candidates.notna()
            if col == TARGET:
                ok &= df.loc[index, TARGET].sub(candidates).abs().eq(20)
            df.loc[ok.index[ok], col] = candidates[ok]


def airport_tables(df):
    known = df[DEST].ne("Unknown")
    reference = df[known & df[LAT].ne(0) & df[LON].ne(0)]
    profile = pd.DataFrame({col: consensus(reference, DEST, col) for col in GEO})
    # Avoid learning a rare typo in the full name.
    names = df.loc[known].groupby(DEST)[NAME].agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) == 1 and s.value_counts().max() >= 2 else None)
    profile[NAME] = names
    # Observed distance bands are 0, 10–30, 80–4983, 8006–11997, 99999
    # when both endpoint codes are present.
    routes = df[known & df[ORIGIN].notna() & df[MILES].between(70, 5200)]
    miles = consensus(routes, [ORIGIN, DEST], MILES)
    return profile, miles


def shift_evidence(df, profile, miles):
    """Use a surviving coordinate to identify destinations independently of miles."""
    diffs = []
    for field in [LAT, LON]:
        reverse = consensus(profile.reset_index(), field, "index")
        rows = df.loc[df[DEST].eq("Unknown") & df[field].ne(0)]
        for origin, value, observed in rows[[ORIGIN, field, MILES]].itertuples(index=False, name=None):
            expected = miles.get((origin, reverse.get(value)))
            if expected is not None:
                diffs.append(int(observed - expected))
    return Counter(diffs)


def reconstruct(raw):
    df = normalize(raw)
    same_flight(df)
    profile, miles = airport_tables(df)
    # First recover airports from surviving metadata. If elevation is shared,
    # use distance only to break ties. Never guess between viable airports.
    partial = df[DEST].eq("Unknown") & df[ZONE].ne("Unknown")
    lookup = {}
    for airport, row in profile.iterrows():
        for col in (LAT, LON, ELEV):
            lookup.setdefault((col, row[col], row[ZONE]), set()).add(airport)
    inferred = []
    for i, row in df.loc[partial].iterrows():
        fields = [c for c in (LAT, LON, ELEV) if row[c] != 0]
        if len(fields) != 1:
            continue
        col = fields[0]
        choices = lookup.get((col, row[col], row[ZONE]), set())
        if len(choices) > 1:
            choices = {a for a in choices if
                       abs(miles.get((row[ORIGIN], a), np.nan) - row[MILES]) == SHIFT}
        if len(choices) != 1:
            continue
        airport = next(iter(choices))
        key = (row[ORIGIN], airport)
        df.at[i, DEST] = airport
        if key in miles:
            df.at[i, MILES] = miles[key]
        else:
            inferred.append(i)

    # For routes missing from the direct table, use the two possible shifts.
    # Require a unique candidate also observed for that destination.
    observed = df.loc[df[ORIGIN].isna()].groupby(DEST)[MILES].agg(set).to_dict()
    for i in inferred:
        distance = df.at[i, MILES]
        options = {distance - SHIFT, distance + SHIFT} & observed.get(df.at[i, DEST], set())
        df.at[i, MILES] = next(iter(options)) if len(options) == 1 else np.nan

    # Reverse lookups for rows retaining the original distance.
    table = pd.DataFrame([(o, a, v) for (o, a), v in miles.items()], columns=[ORIGIN, DEST, MILES])
    origins = consensus(table, [DEST, MILES], ORIGIN)
    arrivals = consensus(table, [ORIGIN, MILES], DEST)
    for i in df.index[df[ORIGIN].isna()]:
        df.at[i, ORIGIN] = origins.get((df.at[i, DEST], df.at[i, MILES]), np.nan)
    for i in df.index[df[DEST].eq("Unknown") & ~partial]:
        df.at[i, DEST] = arrivals.get((df.at[i, ORIGIN], df.at[i, MILES]), "Unknown")

    # Only replace visibly damaged distances. Missing is safer than a sentinel.
    bad = df[MILES].lt(70) | df[MILES].gt(5200)
    for i in df.index[bad]:
        df.at[i, MILES] = miles.get((df.at[i, ORIGIN], df.at[i, DEST]), np.nan)
    for col in GEO + [NAME]:
        replacement = df[DEST].map(profile[col])
        df[col] = replacement.fillna(df[col])
    return df


def broken_target(df):
    # 659–688 minute departures on short routes form a separate cluster.
    # Hawaiian flights can legitimately exceed 600 minutes.
    y = df[TARGET]
    return (y.isna() | y.le(0) | y.gt(1400) |
            (y.between(600, 700) & df[MILES].between(70, 700)
             & ~df[DEST].isin(["HNL", "OGG"])))


def predictors(df):
    """Temporary features for imputation only. Never sent to LightGBM."""
    def minutes(hhmm):
        return hhmm // 100 * 60 + hhmm % 100

    offset = df["arrival_utc_offset"].replace(0, -5)
    elapsed = (minutes(df.planned_arrival_hhmm) - minutes(df.planned_departure_hhmm)
               - 60 * (offset + 5)) % 1440
    return df[[MILES, LAT, LON, "flight_month", "planned_departure_hour",
               "dep_wind_speed_mph", "dep_temperature_f"]].assign(
                   planned_minutes=elapsed, planned_local=minutes(df.planned_arrival_hhmm)
                   - minutes(df.planned_departure_hhmm))


def repair_target(df, method):
    out = df.copy()
    bad = broken_target(df)
    if not bad.any():
        return out
    good = df.loc[~bad]
    if method == "median":
        med = good.groupby(DEST)[TARGET].median()
        estimates = df.loc[bad, DEST].map(med).fillna(good[TARGET].median())
    elif method == "forest":
        x = predictors(df)
        x = x.fillna(x.loc[~bad].median())
        model = RandomForestRegressor(n_estimators=120, min_samples_leaf=6,
                                      random_state=42, n_jobs=1)
        model.fit(x.loc[~bad], good[TARGET])
        estimates = model.predict(x.loc[bad])
    else:
        raise ValueError(method)
    out.loc[bad, TARGET] = np.round(estimates)
    return out


def validate(raw, df):
    if not df.columns.equals(raw.columns) or not df.ID.equals(raw.ID):
        raise ValueError("Changed schema, row order or IDs")
    if df.ID.isna().any() or df.ID.astype(str).str.strip().eq("").any() or not df.ID.is_unique:
        raise ValueError("IDs must be present and unique")
    if not pd.api.types.is_numeric_dtype(df[TARGET]) or not np.isfinite(df[TARGET]).all():
        raise ValueError("Missing or non-numeric target")
