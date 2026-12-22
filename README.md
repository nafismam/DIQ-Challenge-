# DIQ-Challenge-
Data and Information Quality Challenge - Politecnico Di Milano

## Notebook index

| Version | Notebook | What to look for |
|---|---|---|
| V1 | [01 Flight preprocessing](notebooks/01_flight_preprocessing.ipynb) | Original cleaning rules and baseline results |
| V3 | [03 V3 investigation](research_v3/03_v3_investigation.ipynb) | Weather estimates, capping and the V1 comparison |
| V6 | [06 V6 investigation](research_v6/06_v6_investigation.ipynb) | V1, V3 and V6 side by side, with reserved-date results |

## V6 quick start

From the repository root with a Python 3.12 environment activated, run

```bash
python -m pip install -r requirements-dev.txt
python -m research_v6.build "Blend 30 features"
```

The build produces `cleaned_train.csv` and `submission.zip` in `research_v6/builds/blend-30-features/`. See the [V6 report and reproduction instructions](research_v6/README.md) for the alternative candidate, test commands and evaluation results.

## V3 flight cleaning

[Read the comparison with V1](research_v3/V3_vs_V1.md) · [Open the executed notebook](research_v3/03_v3_investigation.ipynb) · [Run the simulations and check the CSV hashes](research_v3/README.md)

V3 keeps all 10,684 IDs and uses 21 features from V2 Compact. Weather estimates suspect durations using similar flights. Capped also adjusts 1,236 other durations, some of which may be genuine. Both are local experiments. The official LightGBM model is unchanged.

From the project root, use a Python 3.12 environment. The following PowerShell commands create one and build both candidates. If you already have the Python 3.12 environment, reuse its interpreter.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv312\Scripts\python.exe -m research_v3.build --capped
.\.venv312\Scripts\python.exe -m research_v3.build
```

| Candidate | Rebuilt CSV and submission.zip location |
|---|---|
| Capped | `data/processed/v3/capped/` |
| Weather | `data/processed/v3/candidate/` |

Each command reads `data/raw/train.csv` and writes `cleaned_train.csv` and `submission.zip` in its own folder. No upload is performed. V1 instructions follow below.

## V1 Windows setup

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

## First experiment

- [Executed notebook with figures and five-fold comparisons](notebooks/01_flight_preprocessing.ipynb)
- [Team briefing and results](reports/team_brief.md)

The original training CSV and starting kit are included. Skip the ZIP import on a normal clone. Run the following in PowerShell from the repository root with the Python 3.12 environment created above.

### Rebuild the median candidate

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe clean.py --method median
Get-FileHash cleaned_train.csv -Algorithm SHA256
.\.venv\Scripts\python.exe starter_kit/make_submission.py cleaned_train.csv
```

On Linux or macOS use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe` and use forward slashes. The cleaner always starts from the original CSV. Both root output files are overwritten when these commands are repeated. Save each candidate privately before testing another version.

| File | Expected SHA-256 |
| --- | --- |
| `data/raw/train.csv` | `3c202b34972df73cb27ffc9a8f2404ad083a8eb93230d58044543a347b2e7d6b` |
| `cleaned_train.csv` (median) | `b0d40318b0ef164fbd7121bdf201a0161d4a3f8a50c951e522a71fe5d31e3ca6` |

This is a local candidate. No Codabench upload is performed. The official scorer stays unchanged. Confirm course rules before using the experimental forest imputer for any upload.

### Run the notebook and checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Open the notebook in VS Code, select the project's Python 3.12 `.venv` kernel, and choose **Run All**. Allow several minutes for 30 fits. The notebook runs from the project root or the notebooks folder. It produces these ignored local files in `data/processed/`.

- `cleaned_train.csv` matches the median command above.
- `changes.csv` records each changed cell by ID with original and replacement values.
- `fold_predictions.csv` contains the out-of-fold predictions for every variant and the observed-subset flag.

The optional local comparison can also be exported with `python clean.py --method forest --out data/processed/forest.csv` in the activated environment. Neither the notebook nor the cleaning command requires a service or API key.
