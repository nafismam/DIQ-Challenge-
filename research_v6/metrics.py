"""Measure both common misses and the tail. Pair uncertainty by day."""
import argparse
import numpy as np
import pandas as pd
from research_v6.clean import RESULTS, TARGET

def metrics(pred):
    methods = pred.columns[pred.columns.get_loc('V1'):]
    rng = np.random.default_rng(600)
    records = []
    for (split,view), block in pred.groupby(['split','view']):
        cohorts = {'all': block, 'rare destination':block[block.rare],
                   'long': block[block.route_miles.ge(1800)],
                   'medium':block[block.route_miles.between(700,1800,inclusive='left')],
                   'short':block[block.route_miles.lt(700)],
                   'single':block[~block.repeated], 'repeated':block[block.repeated]}
        for cohort, data in cohorts.items():
            if len(data)<10:
                continue
            errors=data[methods].sub(data[TARGET],axis=0)
            sq=errors.pow(2)
            bounds={}
            if cohort=='all':
                sizes=data.groupby('date').size().values
                counts=rng.multinomial(len(sizes),np.ones(len(sizes))/len(sizes),2000)
                sums=sq.groupby(data.date).sum()
                resampled=np.sqrt((counts@sums.values)/(counts@sizes)[:,None])
                diff=resampled-resampled[:,methods.get_loc('V3'),None]
                bounds=dict(zip(methods,np.quantile(diff,[.025,.975],axis=0).T))
            cutoff=max(1,int(np.ceil(.05*len(data))))
            for name in methods:
                e=errors[name]
                absolute=e.abs()
                records.append(dict(split=split,view=view,cohort=cohort,n=len(e),method=name,
                                    RMSE=np.sqrt(sq[name].mean()),MAE=absolute.mean(),
                                    MedianAE=absolute.median(),P90=absolute.quantile(.9),
                                    P95=absolute.quantile(.95),Bias=e.mean(),
                                    Over30=int(absolute.gt(30).sum()),
                                    Worst5Mean=absolute.nlargest(cutoff).mean(),
                                    Worst5Share=sq[name].nlargest(cutoff).sum()/sq[name].sum(),
                                    Lower=bounds.get(name,(np.nan,np.nan))[0],
                                    Upper=bounds.get(name,(np.nan,np.nan))[1]))
    return pd.DataFrame(records)

def main(stage):
    p=pd.read_csv(RESULTS/(stage+'_predictions.csv'))
    stats=metrics(p)
    stats.to_csv(RESULTS/(stage+'_metrics.csv'),index=False)
    overview=stats.query("cohort=='all'")
    print(overview.pivot(index='method',columns=['view','split'],values='RMSE').round(3))
    # Compare against a baseline with the same score scale in each split.
    rank=overview.pivot(index='method',columns=['view','split'],values='RMSE')
    print((100*(rank/rank.loc['V3']-1)).mean(axis=1).sort_values().round(3))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage', choices=['development','reserve'])
    main(parser.parse_args().stage)
