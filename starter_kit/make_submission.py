"""Zips cleaned_train.csv into submission.zip, ready to upload on Codabench.

    python make_submission.py cleaned_train.csv
"""
import sys
import zipfile

import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "cleaned_train.csv"
df = pd.read_csv(src, nrows=5)
if any(str(c).startswith("Unnamed:") for c in df.columns):
    sys.exit("Your CSV has an 'Unnamed' index column: save it with df.to_csv(path, index=False).")
with zipfile.ZipFile("submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(src, "cleaned_train.csv")
print("Created submission.zip -> upload it in the 'My Submissions' tab")
