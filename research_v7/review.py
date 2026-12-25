"""Generate compact paired summaries for the notebook and handoff."""
import pandas as pd
from research_v7.data import OUT
from research_v7.score import rank

def summarize(stage):
    df=pd.read_csv(OUT/f'{stage}_metrics.csv')
    all_rows=df[df.cohort=='all']
    table=rank(df)
    change=table.iloc[:,-1].rename('percent_vs_V3')
    summary=all_rows.groupby(['method','view'])[['RMSE','MAE','P95','worst5']].mean().unstack()
    summary.columns=[f'{view}_{metric}' for metric,view in summary.columns]
    summary=summary.join(change).sort_values('percent_vs_V3')
    summary.to_csv(OUT/f'{stage}_comparison.csv')
    return summary

if __name__=='__main__':
    import sys
    print(summarize(sys.argv[1]).round(3).to_string())
