"""Sensitivity check with new development splits after the shortlist was fixed."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from research_v7.data import read, reserve, FLIGHT, OUT, TARGET
from research_v7.run import evaluate

def run():
    raw=read()
    dev=raw.loc[~reserve(raw)]
    names=['V3','V6','Exact core','Strong smoothing','XGBoost core','Ensemble small V3','Stack small']
    jobs=[]
    for split,cols in [('date',FLIGHT[:2]),('flight',FLIGHT)]:
        g=dev.groupby(cols).ngroup()
        for seed in [787,788,789]:
            tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(dev,groups=g))
            jobs.append((split,seed,dev.iloc[tr],dev.iloc[va],names))
    with ProcessPoolExecutor(3) as pool:
        pred=pd.concat(pool.map(evaluate,jobs),ignore_index=True)
    pred.to_csv(OUT/'repeat_predictions.csv',index=False)
    rows=[]
    for (split,seed,view),g in pred.groupby(['split','fold','view']):
        error=g[names].sub(g[TARGET],axis=0)
        for name in names:
            rmse=np.sqrt(error[name].pow(2).mean())
            rows.append(dict(split=split,seed=seed,view=view,n=len(g),method=name,RMSE=rmse,
                MAE=error[name].abs().mean(),percent_vs_V3=100*(rmse/np.sqrt(error.V3.pow(2).mean())-1)))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'repeat.csv',index=False)
    print(result.groupby('method').percent_vs_V3.agg(['mean','min','max']).round(3))

if __name__=='__main__':
    run()
