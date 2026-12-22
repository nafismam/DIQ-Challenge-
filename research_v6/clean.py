"""Estimate plausible flight times from training data for cleaning only."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from research_v2.candidates import COMPACT, SCHEDULE
from research_v3.refine import preparations, cap_extremes
from src.cleaning import DEST, FLIGHT, MILES, ORIGIN, TARGET, WEATHER

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / 'results'
CONTROLS = ['V1', 'V3']

def read():
    return pd.read_csv(ROOT / 'data/raw/train.csv')

def design(frame):
    """Build temporary predictors for a robust duration estimate."""
    distance = frame[MILES]
    def minutes(time):
        return 60*(time // 100) + time % 100
    elapsed = (minutes(frame.planned_arrival_hhmm) - minutes(frame.planned_departure_hhmm)
               - 60*(5 + frame.arrival_utc_offset)) % 1440
    # Use schedule only when it broadly agrees with distance. Clock offsets
    # can be wrong around daylight saving transitions.
    buffer = elapsed - (25 + distance/7.5)
    x = frame[[ORIGIN, DEST, 'airline_code']].fillna('Unknown')
    x['route'] = x[ORIGIN] + '-' + x[DEST]
    x['distance'] = distance
    x['short_distance'] = distance.clip(upper=500)
    x['schedule_residual'] = buffer.where(buffer.between(-70, 130))
    x['hour_sin'] = np.sin(frame.planned_departure_hour * np.pi/12)
    x['hour_cos'] = np.cos(frame.planned_departure_hour * np.pi/12)
    # East/west wind at departure is only a proxy for conditions en route.
    angle = np.deg2rad(frame.dep_wind_direction_deg)
    x['westerly'] = np.sin(angle) * -frame.dep_wind_speed_mph
    x['southerly'] = np.cos(angle) * -frame.dep_wind_speed_mph
    for name in ['dep_temperature_f', 'dep_pressure_mb', 'dep_dewpoint_f']:
        x[name] = frame[name].where(frame.dep_pressure_mb.gt(0))
    x['wind_distance'] = x['westerly'] * distance
    return x

def predictor(train, query, target, repeats):
    categories = [ORIGIN, DEST, 'route', 'airline_code']
    numeric = train.columns.difference(categories)
    prep = ColumnTransformer([('route', OneHotEncoder(handle_unknown='ignore'), categories),
                              ('numeric', make_pipeline(SimpleImputer(strategy='median'),
                                                        StandardScaler()), numeric)])
    x = prep.fit_transform(train)
    # Downweight large training residuals in three passes. Preserve a little
    # more influence for an agreed time from a repeated flight.
    initial_weight = np.where(repeats, 1.65, 1.0)
    weight = initial_weight.copy()
    for _ in range(3):
        model = Ridge(alpha=12.0, solver='lsqr').fit(x, target, sample_weight=weight)
        residual = np.abs(target - model.predict(x))
        threshold = 12 + train.distance.fillna(600)*0.004
        weight = initial_weight * np.minimum(1, threshold/np.maximum(residual, 1))
    return model.predict(prep.transform(query))

def expected_times(frame, bad, repeated):
    donors = frame.loc[~bad].drop_duplicates(FLIGHT)
    x = design(frame)
    values = pd.Series(np.nan, index=frame.index)
    # Each candidate time is estimated without using its own observed target
    # or the labels of its matching copies.
    groups = donors.groupby(FLIGHT[:2]).ngroup()
    for train, held in GroupKFold(4).split(donors, groups=groups):
        a,b = donors.iloc[train], donors.iloc[held]
        values.loc[b.index] = predictor(x.loc[a.index], x.loc[b.index],
                                         a[TARGET], repeated.loc[a.index])
    if bad.any():
        values.loc[bad] = predictor(x.loc[donors.index], x.loc[bad],
                                    donors[TARGET], repeated.loc[donors.index])
    return values, donors

def tables(raw):
    base, _, compact, local, fixed, bad = preparations(raw)
    capped = cap_extremes(fixed,bad,1.5)
    def small(d):
        return d.drop(columns=COMPACT)
    repeated = raw.duplicated(FLIGHT,False)
    expected,donors = expected_times(fixed,bad,repeated)
    # Combine the V3 local estimate and a model that pools across routes.
    imputed = fixed.copy()
    imputed.loc[bad,TARGET] = (0.5*expected.loc[bad]+0.5*fixed.loc[bad,TARGET]).clip(lower=1).round()
    count = fixed[DEST].map(donors.groupby(DEST).size()).fillna(0)
    eligible = ~bad & ~repeated & expected.notna() & fixed[MILES].notna()
    residual = fixed[TARGET] - expected
    spread = 12 + fixed[MILES]*0.009
    clipped = expected + residual.clip(-spread, spread)
    adaptive = imputed.copy()
    edit = eligible & count.ge(12)
    adaptive.loc[edit,TARGET] = clipped.loc[edit].clip(lower=1).round()
    # Sparse and long routes preserve their measured lengths in the first
    # variant. In the second, modest shrinkage tests whether errors are noise.
    protected = adaptive.copy()
    preserve = fixed[MILES].ge(1800) | count.lt(25)
    protected.loc[eligible & preserve,TARGET] = fixed.loc[eligible & preserve,TARGET]
    shrink = adaptive.copy()
    shrink.loc[eligible,TARGET] = (fixed[TARGET] - .40*residual.clip(-45,45))[eligible].clip(lower=1).round()
    stronger = shrink.copy()
    stronger.loc[eligible,TARGET] = (fixed[TARGET] - .7*residual.clip(-45,45))[eligible].clip(lower=1).round()
    # Replace labels on flights with a weak route signal only beyond a large
    # gap. Restrict changes to records without a trustworthy duplicate.
    rare = capped.copy()
    rare.loc[bad,TARGET] = imputed.loc[bad,TARGET]
    flag = eligible & count.lt(20) & residual.abs().gt(30)
    rare.loc[flag,TARGET] = (fixed[TARGET] - .5*residual.clip(-50,50))[flag].clip(lower=1).round()
    no_month = COMPACT + ['flight_month']
    plausible = capped.copy()
    plausible.loc[bad,TARGET] = imputed.loc[bad,TARGET]
    route_skinny = COMPACT + ['arrival_airport_name','arrival_dst_rule','arrival_timezone',
                               'arrival_utc_offset', 'dep_wind_gust_mph','dep_visibility_mi']
    # Follow-up ablation of the two promising development directions.
    gentle = shrink.copy()
    gentle.loc[eligible,TARGET] = (fixed[TARGET] - .20*residual.clip(-45,45))[eligible].clip(lower=1).round()
    schedule_drop = [col for col in COMPACT if col not in ['planned_arrival_hhmm','planned_departure_hhmm']]
    aircraft_drop = [col for col in COMPACT if col not in ['airline_code','aircraft_model','seat_capacity']]
    dual = plausible.copy()
    dual.loc[eligible,TARGET] = (0.50*shrink[TARGET] + 0.50*plausible[TARGET])[eligible].round()
    return {'V1':base, 'V3':small(capped), 'V2 compact':compact,
            'Hybrid imputation':small(plausible), 'Adaptive cap':small(adaptive),
            'Protect long routes':small(protected), 'Shrink 40%':small(shrink),
            'Shrink 70%':small(stronger), 'Sparse routes':small(rare),
            'Shrink no month':shrink.drop(columns=no_month),
            'Hybrid 30 features':plausible.drop(columns=SCHEDULE),
            'Shrink 30 features':shrink.drop(columns=SCHEDULE),
            'Shrink fewer features':shrink.drop(columns=route_skinny),
            'Trim suspect times':small(capped.loc[~bad]),
            'One per flight':small(capped.drop_duplicates(FLIGHT)),
            'Ridge impute only':small(imputed),
            'Gentle 30 features':gentle.drop(columns=SCHEDULE),
            'Shrink with schedule':shrink.drop(columns=schedule_drop),
            'Shrink with aircraft':shrink.drop(columns=aircraft_drop),
            'Blend 30 features':dual.drop(columns=SCHEDULE),
            'Hybrid with aircraft':plausible.drop(columns=aircraft_drop)}
