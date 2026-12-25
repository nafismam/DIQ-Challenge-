"""Follow-up controls for the best development feature set."""
from research_v7.data import TARGET
from research_v7.variants import SMALL, subset, append, jitter

NAMES=['Exact small','Stack small','LightGBM small','CatBoost small','XGBoost small',
       'Extra Trees small','Ensemble small single','Strong smoothing','Teacher only',
       'Ensemble small noise','Ensemble small calendar','Ensemble small carrier',
       'Ensemble small hour','Ensemble small no airports','Ensemble small V3']

def refine(v3,v6,pred,names):
    small=subset(v6,SMALL)
    def labeled(frame,estimate):
        return frame.assign(**{TARGET:estimate})
    def pair(frame):
        return append(frame,labeled(frame,pred.Ensemble))
    avg=(small[TARGET]+pred.Ensemble)/2
    slim=subset(v6,[c for c in SMALL if not c.endswith('_airport')])
    methods={'Exact small':append(small,small),
             'Ensemble small single':labeled(small,avg),
             'Strong smoothing':append(labeled(small,avg),labeled(small,pred.Ensemble)),
             'Teacher only':labeled(small,pred.Ensemble),
             'Ensemble small noise':append(small,labeled(jitter(small),pred.Ensemble)),
             'Ensemble small no airports':pair(slim),
             'Ensemble small V3':pair(subset(v3,SMALL))}
    for extra,col in [('calendar','flight_month'),('carrier','airline_code'),('hour','planned_departure_hour')]:
        methods['Ensemble small '+extra]=pair(subset(v6,SMALL+[col]))
    for method in ['Stack','CatBoost','XGBoost','LightGBM','Extra Trees']:
        methods[method+' small']=append(small,labeled(small,pred[method]))
    return {name:methods[name] for name in names}
