# DIQ-Challenge-
Data and Information Quality Challenge - Politecnico Di Milano

## Windows setup

Use Python 3.12. If the competition files are absent, save the original
`public_data.zip` and `starting_kit.zip` in your user Downloads folder and
run `py -3.12 import_data.py` from the repository root. Existing files are
checked against the archives and never overwritten.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r starter_kit/requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Keep `data/raw/train.csv` unchanged. Use `notebooks/` for exploration,
`src/` for reusable cleaning code, and `data/interim/` and `data/processed/`
for generated datasets. Once your pipeline produces `cleaned_train.csv`,
run `.\.venv\Scripts\python.exe starter_kit/make_submission.py cleaned_train.csv`
from the root to create `submission.zip`.
