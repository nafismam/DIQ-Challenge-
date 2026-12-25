"""Freeze the development winner and representative comparisons before reserve."""
import pandas as pd
from research_v7.data import OUT
from research_v7.run import STAGES

def select():
    results=pd.read_csv(OUT/'development_comparison.csv').sort_values('percent_vs_V3')
    assert set(results.method)=={name for group in STAGES.values() for name in group}
    ranking=results.method.tolist()
    best_stack=next(n for n in ranking if n in ['Stack','Stack core','Stack small'])
    finalists=list(dict.fromkeys([*ranking[:3],'Ensemble small','Extra Trees','XGBoost core',
                                  best_stack,'Exact small','Exact core','Exact V3','V3 plus V6']))
    path=OUT/'locked.txt'
    if path.exists() and path.read_text().splitlines()!=finalists:
        raise RuntimeError('Selection differs from saved list. Inspect development scores first.')
    path.write_text(''.join(n+'\n' for n in finalists))
    print(finalists)
if __name__=='__main__':
    select()
