"""Local simulations only. Each training fold fits the unmodified official scorer."""
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from starter_kit.frozen_model import train_and_predict
from src.cleaning import (DEST, FLIGHT, MILES, NAME, ORIGIN, TARGET,
                          airport_tables, broken_target, normalize)
from src.simulation import proxy_rows
from research_v3.methods import ROOT, OUT, check_table, screen


def prepare_views(train, test):
    """Mark the unchanged evaluation groups and construct one explicit sensitivity test."""
    # Use exactly the observed subset from notebooks 01 and 02 for comparison.
    observed = proxy_rows(test)
    observed &= ~test.loc[observed].duplicated(FLIGHT).reindex(test.index, fill_value=False)
    repeated = test.duplicated(FLIGHT, keep=False)
    features = test.drop(columns=TARGET)
    # This alternative scenario assumes that distances are reliable at prediction
    # time. The only reference values used come from the training partition.
    alternate = normalize(features)
    profiles, routes = airport_tables(normalize(train))
    distance = test[MILES]
    damaged = (distance.isin([0, 99999]) | distance.between(10, 30)
               | distance.between(8000, 12000))
    keys = zip(alternate.loc[damaged, ORIGIN], alternate.loc[damaged, DEST])
    alternate.loc[damaged, MILES] = [routes.get(key, np.nan) for key in keys]
    alternate.loc[damaged, NAME] = alternate.loc[damaged, DEST].map(profiles[NAME])
    views = {
        "observed": observed,
        "single": observed & ~repeated,
        "repeated": observed & repeated,
        "restored": damaged & alternate[MILES].notna(),
        "missing_origin": test[ORIGIN].isna() & ~broken_target(test),
        "damaged": damaged,
        "all": pd.Series(True, index=test.index),
    }
    # The output row carries both predictions so we never overwrite an original test value.
    return views, pd.concat([features, alternate], ignore_index=True)


def run_fold(job):
    split, number, tr, va, trial = job
    raw = pd.read_csv(ROOT / "data/raw/train.csv")
    train, test = raw.iloc[tr], raw.iloc[va]
    views, features = prepare_views(train, test)
    results = pd.DataFrame(dict(ID=test.ID, actual=test[TARGET], fold=number, split=split,
                                date=test.flight_month * 100 + test.flight_day, **views))
    if trial == "screen":
        candidates = screen(train)
    else:
        from research_v3.refine import experiments
        candidates = experiments(train, trial)
    if trial == "final":
        from research_v3.analysis import masked_times
        # Exclude V1 estimates from the reference set used in this separate test.
        from src.cleaning import reconstruct
        restored = reconstruct(train)
        donors = restored.loc[~broken_target(restored)]
        results["mask_median"], results["mask_weather"] = masked_times(donors, test, views["single"])
    for name, table in candidates.items():
        check_table(train, table)
        # Re-read the CSV just like the server. Column types influence LightGBM.
        submitted = pd.read_csv(StringIO(table.to_csv(index=False)))
        pred = train_and_predict(submitted, features, TARGET)
        if not np.isfinite(pred).all():
            raise ValueError(f"Bad predictions for {name}")
        results[name], results["alt_" + name] = np.split(pred, 2)
    return results


def scores(output):
    """Use one pooled error per row. Only the restored view uses alternate features."""
    records = []
    for split, block in output.groupby("split"):
        for view in ["observed", "single", "repeated", "restored", "missing_origin", "damaged", "all"]:
            sample = block[block[view]]
            for key in [c[4:] for c in output if c.startswith("alt_")]:
                column = "alt_" + key if view == "restored" else key
                errors = sample[column] - sample.actual
                records.append([split, view, len(sample), key, errors.abs().mean(),
                                np.sqrt(errors.pow(2).mean())])
    return pd.DataFrame(records, columns=["split", "view", "n", "method", "MAE", "RMSE"])


def simulate(trial, splits, workers):
    raw = pd.read_csv(ROOT / "data/raw/train.csv")
    jobs = []
    for split in splits:
        # Keep all copies of a flight together. Grouping by date also holds out
        # all other departures on the same day. Neither scheme predicts the future.
        keys = FLIGHT if split == "flight" else ["flight_month", "flight_day"]
        groups = raw.groupby(keys).ngroup()
        for i, (tr, va) in enumerate(GroupKFold(5).split(raw, groups=groups), 1):
            assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
            jobs.append((split, i, tr, va, trial))
    with ProcessPoolExecutor(workers) as pool:
        result = pd.concat(pool.map(run_fold, jobs), ignore_index=True)
    for _, block in result.groupby("split"):
        assert sorted(block.ID) == sorted(raw.ID)
    return result.sort_values(["split", "ID"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", default="screen", nargs="?")
    parser.add_argument("--splits", nargs="+", choices=["flight", "date"], default=["flight"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    result = simulate(args.trial, args.splits, args.workers)
    result.to_csv(OUT / (args.trial + "_predictions.csv"), index=False)
    metrics = scores(result)
    metrics.to_csv(OUT / (args.trial + "_scores.csv"), index=False)
    print(metrics.query("view == 'observed'").round(3).to_string(index=False))
