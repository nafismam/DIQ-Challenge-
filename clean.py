"""Rebuild one training candidate without executing the notebook."""
import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.cleaning import TARGET, reconstruct, repair_target, validate

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/train.csv"


def build(method, output):
    if output.resolve() == RAW.resolve():
        raise ValueError("Refusing to overwrite the input")
    raw = pd.read_csv(RAW)
    candidate = repair_target(reconstruct(raw), method)
    validate(raw, candidate)
    if candidate[TARGET].le(0).any():
        raise ValueError("Nonpositive airborne time")
    output.parent.mkdir(exist_ok=True, parents=True)
    candidate.to_csv(output, index=False, lineterminator="\n", encoding="utf-8")
    validate(raw, pd.read_csv(output))
    print(method, len(candidate), "rows", sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["median", "forest"], default="median")
    parser.add_argument("--out", type=Path, default=ROOT / "cleaned_train.csv")
    args = parser.parse_args()
    build(args.method, args.out)
