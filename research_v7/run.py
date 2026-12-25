"""Compare exactly the same held-out flights using the official trainer."""
import argparse
from io import StringIO
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from research_v3.evaluate import prepare_views
from research_v7.data import FLIGHT, TARGET, OUT, read, reserve
from research_v7.variants import CONTROL,LEARNED,COMBINED,make
from starter_kit.frozen_model import train_and_predict

from research_v7.weighting import NAMES

from research_v7.refine import NAMES as FOLLOW
STAGES={'control':CONTROL,'teachers':LEARNED,'combined':COMBINED,'weighting':NAMES,'refine':FOLLOW}

def evaluate(job):
    split,fold,train,test,names=job
    assert set(map(tuple,train[FLIGHT].values)).isdisjoint(map(tuple,test[FLIGHT].values))
    masks,x=prepare_views(train,test)
    keep=masks['observed'] | masks['restored']
    pos=np.flatnonzero(keep)+len(test)*masks['restored'][keep].astype(int).values
    sample=test.loc[keep,['ID',TARGET]].copy()
    sample['split']=split
    sample['fold']=fold
    sample['date']=test.flight_month*100+test.flight_day
    sample['view']=np.where(masks['observed'][keep],'observed','restored')
    sample['repeated']=masks['repeated'][keep]
    sample['miles']=x.iloc[pos].route_miles.values
    for name,table in make(train,names).items():
        submitted=pd.read_csv(StringIO(table.to_csv(index=False)))
        sample[name]=train_and_predict(submitted,x.iloc[pos],TARGET)
        assert np.isfinite(sample[name]).all()
    print(split,fold,len(sample),flush=True)
    return sample

def run(stage,workers):
    raw=read()
    dev=raw.loc[~reserve(raw)]
    jobs=[]
    if stage=='reserve':
        names=['V3','V6',*(OUT/'locked.txt').read_text().splitlines()]
        jobs.append(('reserve',1,dev,raw.loc[reserve(raw)],names))
    else:
        for split,cols,seed in [('flight',FLIGHT,771),('date',FLIGHT[:2],772)]:
            groups=dev.groupby(cols).ngroup()
            groups=np.random.default_rng(seed).permutation(groups.nunique())[groups]
            for i,(tr,va) in enumerate(GroupKFold(3).split(dev,groups=groups),1):
                jobs.append((split,i,dev.iloc[tr],dev.iloc[va],STAGES[stage]))
    with ProcessPoolExecutor(min(workers,len(jobs))) as pool:
        pred=pd.concat(pool.map(evaluate,jobs),ignore_index=True)
    pred.to_csv(OUT/f'{stage}.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=[*STAGES,'reserve'])
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    run(args.stage,args.workers)
