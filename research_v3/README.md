# Running the V3 investigation

Start with [the comparison to V1](V3_vs_V1.md) or open [the executed notebook](03_v3_investigation.ipynb). The `ismam` branch includes the original training data, frozen kit, required V2 helpers and V3 results. After installing dependencies, the notebook and builds run offline.

## Windows and VS Code

Open the repository root containing `requirements-dev.txt` and `data`. From PowerShell in that folder run

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Open `research_v3/03_v3_investigation.ipynb`. Select the Python kernel ending in `.venv312\Scripts\python.exe` and choose **Run All**. The first run reads the included score tables and held-out predictions, repeats the analysis, writes a duration review CSV and rebuilds both ZIPs. Set `REFIT = True` in the first code cell for all 230 official model fits. Keep the notebook in its project folder for imports to work.

## Rebuild only the submission files

Run these commands from the same project root. Use the one for the candidate you intend to reproduce.

| Choice | PowerShell | File below data/processed/v3 |
|---|---|---|
| V3 Capped | `.\.venv312\Scripts\python.exe -m research_v3.build --capped` | `capped/submission.zip` |
| V3 Weather | `.\.venv312\Scripts\python.exe -m research_v3.build` | `candidate/submission.zip` |

Each build uses the original train.csv, checks the output and runs the official packager in a separate directory. Compare SHA-256 on the extracted CSV because ZIP timestamps can differ. In PowerShell, run `Get-FileHash data/processed/v3/*/cleaned_train.csv -Algorithm SHA256`.

| CSV | Expected SHA-256 |
|---|---|
| Capped | `f38c43efa8d640268c068e3e9b28c5e4d973dd886d1c64863ea5b4ab66f5e083` |
| Weather | `061245d59abbf5a33f5c67c7b5734d55182fd55541a6b22af141215e12596e8d` |

## Run from an activated Python 3.12 environment

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m unittest discover -s research_v3 -v
python -m research_v3.build --capped
python -m research_v3.build
```

To repeat the investigations without Jupyter, add the following commands. Reports and individual predictions go to `data/processed/v3`. The shipped summaries stay in `research_v3/results`.

```bash
python -m research_v3.evaluate screen --workers 2
python -m research_v3.evaluate refine --workers 2
python -m research_v3.evaluate smooth --workers 2
python -m research_v3.evaluate final --splits flight date --workers 2
```

The V3 modules separate the cleaning rules (`methods.py`, `refine.py`, `smoothing.py`), validation (`evaluate.py`, `analysis.py`) and packaging (`build.py`). The Extra Trees experiment is only for comparison. Neither candidate build needs to run the simulations. All data changes are reproducible from code.

Only a single candidate ZIP containing `cleaned_train.csv` belongs on Codabench. No command here sends data or modifies the remote repository. If a candidate becomes the team's final submission, include its code, required V2 dependency, pinned requirements and exact chosen command in the grading repository.
