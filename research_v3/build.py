"""Reproduce the chosen V3 candidate from the original CSV and package it."""
import argparse
from hashlib import sha256
import subprocess
import sys
from zipfile import ZipFile

import pandas as pd

from research_v2.candidates import COMPACT, resolve_ties
from research_v3.methods import ROOT, OUT, check_table, local_estimates
from src.cleaning import TARGET, broken_target, reconstruct, repair_target

CANDIDATE = "Compact weather estimate"
RAW_SHA = "3c202b34972df73cb27ffc9a8f2404ad083a8eb93230d58044543a347b2e7d6b"


def candidate(raw, capped=False):
    """Both versions keep V2 columns. The optional cap can change real flights."""
    restored = reconstruct(raw)
    bad = broken_target(restored)
    base = repair_target(restored, "median")
    tied, _ = resolve_ties(base)
    adjusted = local_estimates(tied, bad)
    # A missing donor pool leaves the previous estimate in place.
    pd.testing.assert_series_equal(adjusted.loc[~bad, TARGET], base.loc[~bad, TARGET])
    if capped:
        # Keep this extra transformation separate so its effects can be audited.
        from research_v3.refine import copy_weather, cap_extremes
        adjusted = cap_extremes(copy_weather(raw, adjusted), bad, 1.5)
    return adjusted.drop(columns=COMPACT)


def build(capped=False, folder=None):
    if folder is None:
        folder = OUT / ("capped" if capped else "candidate")
    source = ROOT / "data/raw/train.csv"
    if sha256(source.read_bytes()).hexdigest() != RAW_SHA:
        raise ValueError("The training file differs from the one used in this experiment.")
    raw = pd.read_csv(source)
    output = candidate(raw, capped)
    check_table(raw, output)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "cleaned_train.csv"
    # Explicit line endings make the file identical on Windows and Linux.
    output.to_csv(file, index=False, lineterminator="\n")
    reloaded = pd.read_csv(file)
    check_table(raw, reloaded)
    pd.testing.assert_frame_equal(output, reloaded)
    # The kit writes in its working directory. Isolate this ZIP from V1 and V2.
    subprocess.run([sys.executable, str(ROOT / "starter_kit/make_submission.py"), file.name],
                   cwd=folder, check=True, capture_output=True)
    with ZipFile(folder / "submission.zip") as archive:
        if archive.namelist() != [file.name] or archive.read(file.name) != file.read_bytes():
            raise ValueError("Unexpected submission contents")
    print("Compact cap 1.5" if capped else CANDIDATE, output.shape, file)
    print("CSV SHA-256", sha256(file.read_bytes()).hexdigest())
    return file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capped", action="store_true", help="Build the more aggressive experiment")
    build(capped=parser.parse_args().capped)
