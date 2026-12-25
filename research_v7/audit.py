"""Measure label recovery on development flights with known durations hidden."""
import numpy as np
import pandas as pd
from research_v7.data import read, reserve, FLIGHT, TARGET, OUT
from research_v7.variants import make
from src.simulation import proxy_rows

def audit():
    raw=read()
    dev=raw.loc[~reserve(raw)].reset_index(drop=True)
    mask=proxy_rows(dev) & ~dev.duplicated(FLIGHT,False)
    damaged=dev.copy()
    damaged.loc[mask,TARGET]=0
    names=['V3','V6',*(OUT/'locked.txt').read_text().splitlines()]
    result=[]
    for name,table in make(damaged,names).items():
        first=table.iloc[:len(dev)].reset_index(drop=True)
        assert first.ID.equals(dev.ID)
        # Only original IDs have an answer. Added rows cannot recover a hidden cell.
        error=first.loc[mask,TARGET]-dev.loc[mask,TARGET]
        result.append(dict(method=name,n=len(error),RMSE=np.sqrt(error.pow(2).mean()),
                           MAE=error.abs().mean(),exact=error.eq(0).sum(),
                           features=len(table.columns)-2,training_rows=len(table)))
    result=pd.DataFrame(result)
    result.to_csv(OUT/'mask.csv',index=False)
    print(result.round(3).to_string(index=False))

if __name__=='__main__':
    audit()
