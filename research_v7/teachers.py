"""Cross-fitted auxiliary models used solely for assigning synthetic labels."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from research_v6.clean import design
from research_v7.data import DEST, MILES, FLIGHT, TARGET
from src.cleaning import broken_target
from starter_kit.frozen_model import train_and_predict

def teach(raw,frame):
    """Exclude the entire date of each synthetic label from the model fitting it."""
    # V1's target repair estimates never vote as verified labels. One
    # representative per flight keeps additional copies from dominating.
    mask=~broken_target(raw) & ~frame.duplicated(FLIGHT)
    usable=mask & frame[TARGET].between(10,800)
    dates=raw.groupby(FLIGHT[:2]).ngroup()
    x=design(frame)
    x['latitude']=frame.arrival_latitude
    x['longitude']=frame.arrival_longitude
    x['speed']=frame.dep_wind_speed_mph
    x['humidity']=frame.dep_humidity_pct
    x['visibility']=frame.dep_visibility_mi
    x['calendar']=frame.flight_month
    # Extrapolate a simple mileage trend even for airports missing in one fold.
    trend=12+frame[MILES].fillna(900)/8
    target=(frame[TARGET]-trend).clip(-85,95)
    features=pd.get_dummies(x.drop(columns=['route',DEST]),dtype=float)
    output=pd.DataFrame(index=frame.index)
    for tr,va in GroupKFold(3).split(frame,groups=dates):
        train=frame.iloc[tr].index
        train=train[usable.loc[train]]
        query=frame.iloc[va].index
        assert set(dates.loc[train]).isdisjoint(dates.loc[query])
        # Every training and calibration record is inside the outer training fold.
        fill=features.loc[train].median().fillna(0)
        scaler=StandardScaler()
        fit=scaler.fit_transform(features.loc[train].fillna(fill))
        test=scaler.transform(features.loc[query].fillna(fill))
        y=target.loc[train].values
        models={
            'Forest':RandomForestRegressor(n_estimators=50,min_samples_leaf=6,max_features=.65,
                                           random_state=77,n_jobs=1),
            'Extra Trees':ExtraTreesRegressor(n_estimators=65,min_samples_leaf=6,
                                              random_state=77,n_jobs=1),
            'CatBoost':CatBoostRegressor(iterations=180,depth=6,learning_rate=.07,random_seed=77,
                                         verbose=False,allow_writing_files=False,thread_count=1),
            'XGBoost':XGBRegressor(n_estimators=135,max_depth=5,learning_rate=.06,
                                   random_state=77,n_jobs=1,tree_method='hist'),
            'Neural net':MLPRegressor(hidden_layer_sizes=(48,24),alpha=.5,random_state=77,
                                      early_stopping=True,max_iter=150,learning_rate_init=.003)}
        for name,model in models.items():
            output.loc[query,name]=model.fit(fit,y).predict(test)+trend.loc[query].values
        # This is the base prediction of the two-level teacher. Train a ridge
        # residual correction on one half of unseen dates and apply to the other.
        base=train_and_predict(frame.loc[train],frame.loc[query].drop(columns=TARGET),TARGET)
        output.loc[query,'LightGBM']=base
        stack_x=np.column_stack([test,base/100])
        for a,b in GroupKFold(2).split(stack_x,groups=dates.loc[query]):
            a=a[usable.loc[query[a]].values]
            residual=(frame.loc[query[a],TARGET].values-base[a]).clip(-35,35)
            correction=Ridge(alpha=150).fit(stack_x[a],residual).predict(stack_x[b])
            output.loc[query[b],'Stack']=base[b]+correction.clip(-15,15)
    output['Ensemble']=output.median(axis=1)
    assert np.isfinite(output.values).all()
    return output.clip(lower=5,upper=800).round(3)
