"""Group related flights before fitting or repairing any candidate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from research_v3.evaluate import prepare_views
from research_v3.methods import check_table
from research_v6.clean import read, tables, RESULTS, FLIGHT, DEST, MILES, TARGET
from starter_kit.frozen_model import train_and_predict

# Fix the split before examining V6 results. Earlier versions already used
# this dataset, so these dates are a V6 reserve rather than external data.
def reserve(raw):
    date = raw.flight_month*100+raw.flight_day
    return (date*71+13)%17 < 4

def fold(job):
    split, number, train, held, finalists = job
    assert set(map(tuple,train[FLIGHT].values)).isdisjoint(map(tuple,held[FLIGHT].values))
    masks,features = prepare_views(train,held)
    keep = masks['observed'] | masks['restored']
    pos = np.flatnonzero(keep) + masks['restored'][keep].astype(int).values*len(held)
    records = held.loc[keep, ['ID', TARGET, DEST, MILES]].copy()
    records[MILES] = features.iloc[pos][MILES].to_numpy()
    records['date'] = (held.flight_month*100+held.flight_day)[keep]
    records['split'] = split
    records['fold'] = number
    records['view'] = np.where(masks['observed'][keep],'observed','restored')
    records['repeated'] = masks['repeated'][keep]
    # Define frequency from the training records only.
    variants = tables(train)
    counts = variants['V3'].drop_duplicates(subset=['ID'])[DEST].value_counts()
    records['rare'] = records[DEST].map(counts).fillna(0).lt(25)
    for name,table in variants.items():
        if finalists and name not in finalists:
            continue
        check_table(train,table)
        submitted = pd.read_csv(StringIO(table.to_csv(index=False)))
        pred = train_and_predict(submitted,features.iloc[pos],TARGET)
        assert np.isfinite(pred).all()
        records[name] = pred
    print(split,number,len(records),flush=True)
    return records

FOLLOWUPS = ['Gentle 30 features', 'Shrink with schedule', 'Shrink with aircraft',
             'Blend 30 features', 'Hybrid with aircraft']

def run(stage,workers):
    raw = read()
    dev = raw.loc[~reserve(raw)]
    jobs = []
    if stage == 'reserve':
        choices = (RESULTS/'locked.txt').read_text().splitlines()
        jobs.append(('reserve',1,dev,raw.loc[reserve(raw)], ['V1','V3',*choices]))
    else:
        for split,seed in [('flight',31),('repeat',73),('date',45)]:
            keys = FLIGHT[:2] if split=='date' else FLIGHT
            group = dev.groupby(keys).ngroup()
            group = np.random.default_rng(seed).permutation(group.nunique())[group]
            for i,(tr,va) in enumerate(GroupKFold(3).split(dev,groups=group),1):
                jobs.append((split,i,dev.iloc[tr],dev.iloc[va],FOLLOWUPS if stage=='followup' else []))
    with ProcessPoolExecutor(min(workers,len(jobs))) as pool:
        output = pd.concat(pool.map(fold,jobs),ignore_index=True)
    if stage=='followup':
        first = pd.read_csv(RESULTS/'development_predictions.csv').drop(columns=FOLLOWUPS,errors='ignore')
        identifiers = list(output.columns[:10])
        paired = first.merge(output,on=identifiers,validate='one_to_one')
        assert len(paired)==len(first)==len(output)
        paired.to_csv(RESULTS/'development_predictions.csv',index=False)
    else:
        output.to_csv(RESULTS/(stage+'_predictions.csv'),index=False)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['development','followup','reserve'])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    run(args.stage,args.workers)
