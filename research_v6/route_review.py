"""Review error concentration using routes with visible airport codes."""
import numpy as np
import pandas as pd
from research_v6.clean import RESULTS, read, TARGET, ORIGIN, DEST, MILES

def main(stage):
    p=pd.read_csv(RESULTS/(stage+'_predictions.csv'))
    raw=read().set_index('ID')
    observed=p.query("view=='observed'").copy()
    observed[ORIGIN]=observed.ID.map(raw[ORIGIN])
    methods=p.columns[p.columns.get_loc('V1'):]
    report=[]
    for (split,origin,dest),g in observed.groupby(['split',ORIGIN,DEST]):
        for name in methods:
            e=g[name]-g[TARGET]
            report.append((split,origin,dest,len(g),round(g[MILES].median(),1),name,
                           np.sqrt(e.pow(2).mean()),e.abs().mean(),e.pow(2).sum()))
    routes=pd.DataFrame(report,columns=['split',ORIGIN,DEST,'n','distance','method',
                                        'RMSE','MAE','squared_error'])
    routes.to_csv(RESULTS/(stage+'_routes.csv'),index=False)
    observed['V3 absolute error']=observed.V3.sub(observed[TARGET]).abs()
    top=observed.sort_values('V3 absolute error',ascending=False).groupby('split').head(12)
    top.to_csv(RESULTS/(stage+'_largest_errors.csv'),index=False)
    print(top[['ID',ORIGIN,DEST,MILES,TARGET,'V3','V3 absolute error']].head(6).round(2).to_string(index=False))

if __name__=='__main__':
    import sys
    main(sys.argv[1])
