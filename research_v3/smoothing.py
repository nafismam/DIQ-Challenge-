"""Diagnostic only. Check whether noisy durations make the frozen model overfit."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from src.cleaning import DEST, FLIGHT, MILES, TARGET, WEATHER


def smooth(table, bad, strength):
    """Blend singleton durations with estimates from trees that did not see that flight."""
    # A repeated flight may have a good original, so leave all of its copies alone.
    # Only use a single vote per flight when learning expected durations.
    donors = table.loc[~bad].drop_duplicates(FLIGHT)
    cols = [MILES, "arrival_latitude", "arrival_longitude", "planned_departure_hour", *WEATHER]
    x = donors[cols].fillna(donors[cols].median())
    model = ExtraTreesRegressor(n_estimators=100, random_state=47, min_samples_leaf=6,
                                bootstrap=True, oob_score=True, n_jobs=1)
    model.fit(x, donors[TARGET])
    # Bootstrap sampling leaves each flight out of some trees. Average only those
    # trees for that flight. Avoid extrapolation for rare or ambiguous routes.
    eligible = (~table.duplicated(FLIGHT, keep=False).loc[donors.index]
                & donors[DEST].map(donors[DEST].value_counts()).ge(25)
                & donors[DEST].ne("Unknown") & donors[MILES].notna())
    delta = (model.oob_prediction_ - donors[TARGET]).clip(-30, 30)
    output = table.copy()
    blended = (donors[TARGET] + strength * delta).round()
    output.loc[donors.index[eligible], TARGET] = blended.loc[eligible]
    return output
