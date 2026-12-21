"""Reproducible, group-separated comparisons using the official scorer."""
from io import StringIO

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from starter_kit.frozen_model import train_and_predict
from src.cleaning import (DEST, FLIGHT, LAT, MILES, ORIGIN, TARGET, broken_target,
                          normalize, reconstruct, repair_target, validate)

VARIANTS = ["Raw", "Text", "Reconstructed", "Median", "Forest", "No miles"]


def proxy_rows(test):
    """Fixed evaluation subset with observed endpoints, mileage and plausible labels."""
    return (test[ORIGIN].str.fullmatch("[A-Z]{3}", na=False)
            & test[DEST].str.fullmatch("[A-Z]{3}", na=False)
            & test[MILES].between(70, 5200) & test[LAT].ne(0)
            & test.dep_pressure_mb.gt(0) & ~broken_target(test))


def simulate(raw):
    groups = raw.groupby(FLIGHT).ngroup()
    splits = GroupKFold(n_splits=5).split(raw, groups=groups)
    outputs = []
    for fold, (tr, va) in enumerate(splits, 1):
        assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
        train, test = raw.iloc[tr], raw.iloc[va]
        features = reconstruct(train)
        median = repair_target(features, "median")
        variants = [train, normalize(train), features, median, repair_target(features, "forest"),
                    median.drop(columns=MILES)]
        # Keep raw validation features and labels identical across variants.
        # Count each flight once, except for the explicit all-row diagnostic.
        once = ~test.duplicated(FLIGHT)
        proxy = proxy_rows(test)
        proxy &= ~test.loc[proxy].duplicated(FLIGHT).reindex(test.index, fill_value=False)
        out = pd.DataFrame({"ID": test.ID, "fold": fold, "proxy": proxy, "once": once,
                            "actual": test[TARGET]})
        for name, variant in zip(VARIANTS, variants):
            validate(train.drop(columns=MILES) if name == "No miles" else train, variant)
            submitted = pd.read_csv(StringIO(variant.to_csv(index=False)))
            out[name] = train_and_predict(submitted, test.drop(columns=TARGET), TARGET)
        outputs.append(out)
    result = pd.concat(outputs).sort_index()
    assert result.ID.equals(raw.ID) and np.isfinite(result[VARIANTS]).all().all()
    return result


def metrics(results):
    error = results[VARIANTS].sub(results.actual, axis=0)
    return pd.DataFrame({"MAE": error.abs().mean(),
                         "RMSE": np.sqrt(error.pow(2).mean())})


def mask_test(raw):
    """Hide known mileage and target in separate trials, with no sibling in training."""
    unique = raw.loc[~raw.duplicated(FLIGHT, keep=False)]
    probe = unique.loc[proxy_rows(unique)].sample(frac=0.4, random_state=42)
    trials = []
    for col, value in [(MILES, 99999), (TARGET, 0)]:
        masked = raw.copy()
        masked.loc[probe.index, col] = value
        fixed = reconstruct(masked)
        for method in (["lookup"] if col == MILES else ["median", "forest"]):
            guess = fixed if method == "lookup" else repair_target(fixed, method)
            error = (guess.loc[probe.index, col] - probe[col]).abs()
            trials.append([col, method, len(probe), error.count(), error.eq(0).sum(), error.mean()])
    return pd.DataFrame(trials, columns=["Field", "Method", "Masked", "Estimated", "Exact", "MAE"])
