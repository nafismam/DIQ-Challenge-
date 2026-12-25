"""Generate paired training examples using only the supplied training fold."""
import numpy as np
import pandas as pd
from research_v6.clean import tables
from research_v7.data import DEST, MILES, ORIGIN, TARGET, WEATHER, FLIGHT
from src.cleaning import broken_target

CORE = [MILES, ORIGIN, DEST, 'arrival_latitude', 'arrival_longitude',
        'flight_month','planned_departure_hour','airline_code','dep_temperature_f',
        'dep_dewpoint_f','dep_pressure_mb','dep_wind_direction_deg','dep_wind_speed_mph',
        'dep_visibility_mi','dep_precipitation_in']
SMALL = [c for c in CORE if c not in ['flight_month','airline_code','planned_departure_hour',
                                     'dep_visibility_mi','dep_precipitation_in']]
CONTROL = ['V3','V6','V6 core','V6 small','Exact V3','Exact V6','Exact core','V3 plus V6',
           'Raw plus repaired','Median plus weather','Jitter','Jitter core','Seasonal pairing']
MODELS = ['LightGBM','Stack','Forest','Extra Trees','CatBoost','XGBoost','Neural net','Ensemble']
LEARNED = MODELS + ['Confidence','Ensemble single','Ensemble core','Ensemble small',
                    'Stack core','Ensemble jitter','Ensemble 30','Stack single']
COMBINED = ['Local mix','Local mix core','Local mix small','Local mix ensemble',
            'Confident mix','Smooth quarter','Smooth three quarters','Extra Trees core',
            'CatBoost core','Forest core','XGBoost core']

def subset(frame, inputs):
    return frame.loc[:,frame.columns.isin(['ID',TARGET,*inputs])].copy()

def append(base, extra):
    """Preserve the original records and issue entirely new IDs for the extra set."""
    extra = extra[base.columns].copy()
    extra['ID'] = np.arange(1000001,1000001+len(extra))
    return pd.concat([base,extra],ignore_index=True)

def jitter(table):
    """Small sensor perturbations. Keep route, calendar and duration intact."""
    noisy = table.copy()
    rng = np.random.default_rng(763)
    thermal = rng.normal(0,1.2,len(noisy))
    for col in ['dep_temperature_f','dep_dewpoint_f']:
        noisy[col] += thermal
    noisy['dep_pressure_mb'] += rng.normal(0,.6,len(noisy))
    noisy['dep_wind_speed_mph'] *= rng.uniform(.92,1.08,len(noisy))
    noisy['dep_wind_direction_deg'] = (noisy.dep_wind_direction_deg+rng.normal(0,6,len(noisy)))%360
    return noisy

def local_mix(base, times):
    """Interpolate continuous weather and duration with a nearby same-route donor."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(79)
    extra = base.copy()
    extra[TARGET] = times
    x = base[['dep_temperature_f','dep_wind_speed_mph','dep_pressure_mb']].copy()
    x = x.fillna(x.median()) / [10,6,8]
    columns = [c for c in WEATHER if c in base and c not in
               ['dep_wind_direction_deg','dep_precipitation_in','dep_visibility_mi']]
    for _,g in base.groupby([ORIGIN,DEST]):
        if len(g)<4:
            continue
        coords = x.loc[g.index].to_numpy()
        neighbors = NearestNeighbors(n_neighbors=4).fit(coords).kneighbors(coords,return_distance=False)
        indices = neighbors[np.arange(len(g)),rng.integers(1,4,len(g))]
        donor = extra.loc[g.index].iloc[indices]
        for c in [*columns,TARGET]:
            old = extra.loc[g.index,c]
            extra.loc[g.index,c] = (.65*old+.35*donor[c].values).fillna(old)
    return extra

def make(raw, names):
    existing = tables(raw)
    v3, v6 = existing['V3'],existing['Blend 30 features']
    core, small = subset(v6,CORE),subset(v6,SMALL)
    outputs = {}
    def add(name, base, extra=None):
        if name in names:
            outputs[name] = base if extra is None else append(base,extra)
    add('V3',v3)
    add('V6',v6)
    add('V6 core',core)
    add('V6 small',small)
    add('Exact V3',v3,v3)
    add('Exact V6',v6,v6)
    add('Exact core',core,core)
    add('V3 plus V6',v3,v6)
    coarse = raw[v3.columns].copy()
    coarse[TARGET] = v3[TARGET]
    add('Raw plus repaired',v3,coarse)
    add('Median plus weather',existing['V2 compact'],existing['Ridge impute only'])
    perturb = jitter(v6)
    add('Jitter',v6,perturb)
    add('Jitter core',core,perturb)
    # Test the suspected date mismatch by drawing a coherent month from
    # supported flights with similar temperatures for synthetic rows only.
    seasonal = core.copy()
    refs = raw[raw.duplicated(FLIGHT,False)&raw.dep_pressure_mb.gt(0)].drop_duplicates(FLIGHT)
    if len(refs):
        rng=np.random.default_rng(781)
        temp=refs.dep_temperature_f.to_numpy()
        def choose(t):
            weight=np.nan_to_num(np.exp(-.5*((temp-t)/6)**2))
            if weight.sum()==0:
                return np.nan
            return rng.choice(refs.flight_month.to_numpy(),p=weight/weight.sum())
        seasonal['flight_month'] = core.dep_temperature_f.map(choose).fillna(core.flight_month)
    add('Seasonal pairing',core,seasonal)
    from research_v7.refine import NAMES as FOLLOW,refine
    if set(names).intersection(LEARNED+COMBINED+FOLLOW):
        from research_v7.teachers import teach
        repaired = existing['V1']
        preds = teach(raw,repaired)
        if set(names).intersection(FOLLOW):
            outputs.update(refine(v3,v6,preds,[n for n in names if n in FOLLOW]))
        for label in MODELS:
            add(label,v3,v3.assign(**{TARGET:preds[label]}))
        reliable = preds[MODELS[:-1]].std(axis=1).le(5) & preds.Ensemble.sub(v3[TARGET]).abs().le(20)
        extra = v6.assign(**{TARGET:preds.Ensemble})
        add('Confidence',v3,extra.loc[reliable])
        add('Ensemble core',core,extra)
        add('Ensemble small',small,extra)
        add('Ensemble 30',v6,extra)
        add('Stack core',core,core.assign(**{TARGET:preds.Stack}))
        add('Ensemble jitter',core,perturb.assign(**{TARGET:preds.Ensemble}))
        for label in ['Ensemble','Stack']:
            add(label+' single', v3.assign(**{TARGET:(v3[TARGET]+preds[label])/2}))
        if set(names).intersection(COMBINED):
            mix = local_mix(v6,v6[TARGET])
            add('Local mix',v6,mix)
            add('Local mix core',core,mix)
            add('Local mix small',small,mix)
            mix_pred = local_mix(v6,preds.Ensemble)
            add('Local mix ensemble',core,mix_pred)
            add('Confident mix',core,mix_pred.loc[reliable])
            for w,label in [(.25,'Smooth quarter'),(.75,'Smooth three quarters')]:
                add(label,core,extra.assign(**{TARGET:(1-w)*v6[TARGET]+w*preds.Ensemble}))
            for label in ['Forest','CatBoost','XGBoost','Extra Trees']:
                add(label+' core',core,core.assign(**{TARGET:preds[label]}))
    from research_v7.weighting import NAMES, distribute
    weights = [name for name in names if name in NAMES]
    if weights:
        if 'Rare plus stack' in weights and not set(names).intersection(LEARNED+COMBINED+FOLLOW):
            from research_v7.teachers import teach
            preds = teach(raw,existing['V1'])
        outputs.update(distribute(raw,v3,v6,weights,preds if 'Rare plus stack' in weights else None))
    assert set(outputs)==set(names)
    for result in outputs.values():
        assert result.ID.is_unique and result.ID.notna().all()
        assert np.array_equal(result.ID.iloc[:len(raw)],raw.ID)
        assert np.isfinite(result[TARGET]).all() and result[TARGET].gt(0).all()
        assert set(result)<=set(raw)
    return outputs
