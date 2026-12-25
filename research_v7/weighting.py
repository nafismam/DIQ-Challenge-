"""Allocate a fixed synthetic budget across routes without adding any columns."""
import numpy as np
from research_v7.data import DEST, MILES, FLIGHT
from research_v7.variants import append, subset, CORE

NAMES=['Rare routes','Long routes','Supported flights','Rare plus blend','Rare plus stack',
       'Rare plus noise','V3 core twice','V3 plus V6 core']

def distribute(raw, v3, v6, names, teachers=None):
    """Use deterministic proportional allocation. Copy counts sum to len(raw)."""
    original=subset(v6,CORE)
    alternate=original.copy()
    shared=original.columns.intersection(v3.columns)
    alternate[shared]=v3[shared]  # Keep the V6 airline code missing from compact V3.
    def draw(weight):
        fraction=len(raw)*weight/weight.sum()
        count=np.floor(fraction).astype(int)
        # Allocate remaining copies to the largest fractional parts.
        order=np.argsort(-(fraction-count),kind='stable')
        count[order[:len(raw)-count.sum()]]+=1
        return np.repeat(np.arange(len(raw)),count)
    counts=v6[DEST].map(v6[DEST].value_counts()).fillna(1).to_numpy()
    rare=draw(np.clip(np.sqrt(80/counts),.7,6))
    long=draw(np.where(v6[MILES].ge(1800),3.,1.))
    support=draw(np.where(raw.duplicated(FLIGHT,False),3.,1.))
    choices={'Rare routes':(original,original.iloc[rare]),
             'Long routes':(original,original.iloc[long]),
             'Supported flights':(original,original.iloc[support]),
             'Rare plus blend':(original,alternate.iloc[rare]),
             'V3 core twice':(alternate,alternate),
             'V3 plus V6 core':(alternate,original)}
    if 'Rare plus noise' in names:
        from research_v7.variants import jitter
        choices['Rare plus noise']=(original,jitter(original.iloc[rare]))
    if 'Rare plus stack' in names:
        extra=original.assign(airborne_minutes=teachers.Stack)
        choices['Rare plus stack']=(original,extra.iloc[rare])
    return {name:append(*choices[name]) for name in names}
