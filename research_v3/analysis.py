"""Small checks that make the limits of the simulation visible."""
import numpy as np
import pandas as pd
from src.cleaning import TARGET, broken_target, normalize, repair_target
from research_v3.methods import local_estimates


def masked_times(train, test, single):
    """Hide plausible durations, then compare the two replacement rules directly."""
    # No other copy of the held-out flight may serve as a donor. The caller has
    # already grouped flights and prepared the training rows separately.
    hidden = normalize(test.loc[single])
    hidden[TARGET] = 0.0
    pool = pd.concat([train, hidden])
    unknown = pd.Series(pool.index.isin(hidden.index), index=pool.index)
    assert broken_target(pool).equals(unknown)
    median = repair_target(pool, "median")
    nearby = local_estimates(median, unknown)
    return median.loc[unknown, TARGET], nearby.loc[unknown, TARGET]


def intervals(predictions, comparisons, repeats=3000):
    """Paired differences in RMSE. Sample whole calendar dates with replacement."""
    records = []
    rng = np.random.default_rng(2027)
    for split, rows in predictions.loc[predictions.observed].groupby("split"):
        # Resample the same days for each method and preserve the number of
        # records on each sampled day. This keeps comparisons paired.
        sizes = rows.groupby("date").size().to_numpy()
        draws = rng.integers(len(sizes), size=(repeats, len(sizes)))
        totals = sizes[draws].sum(axis=1)
        def rmse(name):
            squared = (rows[name] - rows.actual).pow(2)
            sums = squared.groupby(rows.date).sum().to_numpy()
            return np.sqrt(squared.mean()), np.sqrt(sums[draws].sum(axis=1) / totals)
        for candidate, reference in comparisons:
            a, sampled_a = rmse(candidate)
            b, sampled_b = rmse(reference)
            low, high = np.quantile(sampled_a - sampled_b, [0.025, 0.975])
            records.append([split, candidate, reference, a-b, low, high])
    return pd.DataFrame(records, columns=["split","candidate","reference","delta","low","high"])
