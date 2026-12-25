"""One fixed date reserve. Teach and augment only inside the training portion."""
import numpy as np
import pandas as pd
from pathlib import Path
from research_v6.clean import read
from src.cleaning import FLIGHT, TARGET, DEST, ORIGIN, MILES, WEATHER

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'

def reserve(rows):
    dates=rows.flight_month*100+rows.flight_day
    days=np.sort(dates.unique())
    chosen=np.random.default_rng(719).choice(days,len(days)//5,replace=False)
    return dates.isin(chosen)
