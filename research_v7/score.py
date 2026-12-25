"""One primary criterion plus paired estimates, tail and subgroup diagnostics."""
import sys
import numpy as np
import pandas as pd
from research_v7.data import OUT,TARGET
from research_v7.run import STAGES

def read_predictions(stage):
    if stage=='reserve':
        return pd.read_csv(OUT/'reserve.csv')
    data=pd.read_csv(OUT/'control.csv')
    keys=list(data.columns[:8])
    for step in list(STAGES)[1:]:
        file=OUT/f'{step}.csv'
        if file.exists():
            more=pd.read_csv(file)
            merged=data.merge(more,on=keys,validate='one_to_one')
            assert len(merged)==len(data)==len(more)
            data=merged
    return data

def scores(data):
    methods=list(data.columns[8:])
    rows=[]
    rng=np.random.default_rng(744)
    for (split,view),g in data.groupby(['split','view']):
        assert g.ID.is_unique
        for label,sample in [('all',g),('long',g[g.miles>=1800]),('short',g[g.miles<700]),
                             ('repeated',g[g.repeated]),('single',g[~g.repeated])]:
            if len(sample)<10:
                continue
            e=sample[methods].sub(sample[TARGET],axis=0)
            assert np.isfinite(e.values).all()
            sq=e.pow(2)
            bounds={}
            if label=='all':
                sizes=sample.groupby('date').size().values
                counts=rng.multinomial(len(sizes),np.ones(len(sizes))/len(sizes),2000)
                rms=np.sqrt((counts@sq.groupby(sample.date).sum().values)/(counts@sizes)[:,None])
                for ref in ['V3','V6']:
                    delta=rms-rms[:,[methods.index(ref)]]
                    bounds[ref]=dict(zip(methods,np.quantile(delta,[.025,.975],axis=0).T))
            for method in methods:
                absolute=e[method].abs()
                row=dict(split=split,view=view,cohort=label,method=method,n=len(sample),
                         RMSE=np.sqrt(sq[method].mean()),MAE=absolute.mean(),median=absolute.median(),
                         bias=e[method].mean(),P90=absolute.quantile(.9),P95=absolute.quantile(.95),
                         P99=absolute.quantile(.99),over30=absolute.gt(30).mean(),
                         worst5=absolute.nlargest(int(np.ceil(len(sample)*.05))).mean())
                for ref in bounds:
                    row[f'low_{ref}'],row[f'high_{ref}']=bounds[ref][method]
                rows.append(row)
    return pd.DataFrame(rows)

def rank(stats):
    # Each split and input scenario gets equal weight despite different sizes.
    full=stats.query("cohort=='all'")
    table=full.pivot(index='method',columns=['view','split'],values='RMSE')
    table['percent_vs_V3']=100*(table/table.loc['V3']-1).mean(axis=1)
    return table.sort_values('percent_vs_V3')

if __name__=='__main__':
    stage=sys.argv[1]
    result=scores(read_predictions(stage))
    result.to_csv(OUT/f'{stage}_metrics.csv',index=False)
    print(rank(result).round(3).to_string())
