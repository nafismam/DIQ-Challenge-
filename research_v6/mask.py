"""Synthetic check of imputation, distinct from public reconstruction."""
from research_v6.clean import read, tables, RESULTS, TARGET, FLIGHT
from research_v6.run import reserve
from src.simulation import proxy_rows
import pandas as pd
import numpy as np

def audit():
    raw=read()
    dev=raw.loc[~reserve(raw)]
    known=dev.loc[proxy_rows(dev)&~dev.duplicated(FLIGHT,False)]
    masked=dev.copy()
    # Hide every eligible singleton concurrently to prevent donor leakage.
    masked.loc[known.index,TARGET]=0
    repairs=tables(masked)
    output=[]
    for name in ['V1','V3','Hybrid imputation','Ridge impute only']:
        e=repairs[name].loc[known.index,TARGET]-known[TARGET]
        output.append(dict(method=name,n=len(e),RMSE=np.sqrt(e.pow(2).mean()),
                           MAE=e.abs().mean(),exact=e.eq(0).sum()))
    result=pd.DataFrame(output)
    result.to_csv(RESULTS/'mask.csv',index=False)
    print(result.round(3).to_string(index=False))

if __name__=='__main__':
    audit()
