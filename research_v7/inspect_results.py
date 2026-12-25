"""Summarize the packaged CSVs and inspect the largest held-out mistakes."""
from hashlib import sha256
import pandas as pd
from research_v7.data import read, TARGET, OUT, HERE, ORIGIN, DEST
from research_v7.variants import CORE

def inspect():
    raw=read()
    manifest=[]
    for file in sorted((HERE/'builds').glob('*/cleaned_train.csv')):
        table=pd.read_csv(file)
        changes=(table[TARGET].iloc[:len(raw)]!=raw[TARGET]).sum()
        manifest.append(dict(candidate=file.parent.name,rows=len(table),inputs=len(table.columns)-2,
                             changed_original_times=changes,sha256=sha256(file.read_bytes()).hexdigest()))
    pd.DataFrame(manifest).to_csv(OUT/'build_manifest.csv',index=False)
    paired=pd.read_csv(HERE/'builds/xgboost-core/cleaned_train.csv')
    example=raw[['ID',ORIGIN,DEST,TARGET]].head(8).copy().rename(columns={TARGET:'raw_minutes'})
    example['V6_minutes']=paired[TARGET].head(8)
    example['new_ID']=paired.ID.iloc[len(raw):len(raw)+8].values
    example['XGBoost_minutes']=paired[TARGET].iloc[len(raw):len(raw)+8].values
    example['pair_mean']=(example.V6_minutes+example.XGBoost_minutes)/2
    assert paired[CORE].head(len(raw)).equals(paired[CORE].tail(len(raw)).reset_index(drop=True))
    example.to_csv(OUT/'example.csv',index=False)
    predictions=pd.read_csv(OUT/'reserve.csv')
    predictions=predictions.merge(raw[['ID',ORIGIN,DEST]],on='ID',validate='one_to_one')
    for method in ['V3','V6','XGBoost core','Strong smoothing']:
        predictions[method+' error']=(predictions[method]-predictions[TARGET]).abs()
    top=predictions.sort_values('XGBoost core error',ascending=False).groupby('view').head(12)
    top.to_csv(OUT/'largest_errors.csv',index=False)

if __name__=='__main__':
    inspect()
