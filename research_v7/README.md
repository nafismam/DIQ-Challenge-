# V7 · Which second training example helps the frozen model?

[Download the verified XGBoost core submission](submission.zip) · [Open the executed notebook](07_v7_augmentation.ipynb) · [Rebuild locally](#reproduce-from-the-project-root)
**First public trial for RMSE — XGBoost core.** It led the reserved-date comparison when both evaluation groups counted equally. **Strong smoothing** won development and the extra splits. It changes almost every original time and recovered zero masked durations exactly. **Ensemble small V3** keeps V3's original times and makes fewer edits. The competition's hidden answers remain unknown. No V7 submission was made.

The screenshot showed 21,368 rows for the three leaders, twice our 10,684. It did not reveal their method or full feature counts. This experiment tests possible explanations. The strongest methods here use a model to assign a different duration to a second copy of each flight. Every prediction below comes from the unchanged official LightGBM model. The RMSE of 8.0303 in the screenshot and the goal of 9.5 are on a different test set. We have no evidence V7 reaches either number.

## Results in minutes

| Training table | Development change vs V3 | Reserve observed RMSE | MAE | Reserve restored RMSE | MAE | Reserve change vs V3 |
|---|---:|---:|---:|---:|---:|---:|
| V3 capped | 0.00% | 13.809 | 9.178 | 13.847 | 9.773 | 0.00% |
| V6 blend | −0.47% | **12.838** | 8.443 | 13.799 | 9.787 | −3.69% |
| Exact V3 copies | −1.83% | 13.877 | 9.115 | 13.773 | 9.708 | −0.02% |
| Exact core copies | −2.39% | 13.751 | 9.332 | 13.563 | 9.682 | −1.23% |
| LightGBM + ridge, Stack small | −3.40% | 13.716 | 9.014 | 13.675 | 9.668 | −0.96% |
| Ensemble small V3 | −4.70% | 13.235 | 8.655 | 13.632 | 9.633 | −2.85% |
| Ensemble small without airport codes | −4.95% | 13.020 | **8.335** | 13.589 | 9.662 | −3.79% |
| Strong smoothing | **−5.31%** | 13.041 | 8.574 | 13.587 | 9.662 | −3.72% |
| XGBoost core | −4.46% | 12.915 | 8.658 | **13.484** | 9.606 | **−4.55%** |

Percentages average the proportional RMSE change in each evaluation group. Negative numbers favor the new table. The two reserve groups are 145 observed flights and 998 rows with restored mileage. Their sizes and label reliability differ. The choice to weight them equally affects which method wins. V6 remains competitive on the cleaner-looking group.

## How to interpret the experiment

- **Split first.** V7 reserved 2,190 rows on a random fifth of calendar dates, seed 719. Earlier versions had access to the full input. This is a new V7 holdout within the same public data. It cannot provide an independent external test.
- **Compare like with like.** On 8,494 development rows, we used two sets of three folds. One keeps matching flight records together and one keeps whole dates together. All repairs and augmentation use only each outer training partition. Each method is serialized to CSV, read back and trained by the original scorer. We scored 48 initial methods then 15 refinements, totaling 378 outer development fits. The shortlist in results/locked.txt was fixed before scoring the reserve with the 11 finalists and V3 and V6.
- **Two imperfect checks.** Observed uses one plausible entry per matching flight with valid-looking airport codes, observed mileage, nonzero latitude, positive pressure and a plausible duration. Restored uses rows with obvious mileage damage where training routes provide a replacement. It also normalizes the fields and uses training airport names. These 3,534 date-grouped and 3,463 flight-grouped development rows can include duplicates and incorrect durations. We retained the recorded reference times. Both checks use identical rows across candidates within each split.
- **Uncertainty.** Resampling whole dates 2,000 times with predictions fixed gives XGBoost core RMSE differences versus V3 of −0.894 minutes on observed flights (95% interval −1.575 to −0.236) and −0.363 on restored mileage (−0.675 to −0.059). Compared with V6, the intervals are −0.637 to +0.969 and −0.537 to −0.084. These intervals omit refitting and multiple comparisons. Choosing a favorite after seeing 13 reserve scores can overstate its advantage.
- **Sensitivity.** After scoring the reserve we reran seven existing methods on six additional development splits, each holding out 25% of dates or flight groups. Across 12 comparisons, Strong smoothing beat V3 in 12 with a mean change of −5.97%, Ensemble small V3 in 12 with −4.46%, and XGBoost core in 11 with −3.97%. These checks overlap. No settings were changed after opening the reserve.

## What worked and what failed

1. **Copying alone gave mixed results.** Exact V3 nearly tied V3 on reserve. Repeating rows can change the effect of LightGBM's 20-sample leaf threshold. With the same 15 inputs and original V6 records, replacing copied times with XGBoost predictions improved both reserve RMSEs over Exact core. The first JFK–ONT training pair has labels 330 and 316.744 minutes. Both examples share inputs, so the pair pulls the learned duration toward 323.372.
2. **The requested model on top of LightGBM helped modestly.** A ridge model learned errors of LightGBM on held-out training dates and corrected predictions on separate dates. With ten inputs, this improved development change from −3.24% to −3.40%. The final scorer still sees a CSV. The stacked model has no access to the competition test data.
3. **A broader ensemble reduced large mistakes.** Other teachers learned deviations from a simple mileage trend using weather, schedule and geography. Training excludes visibly broken raw targets and keeps one representative per flight. The ensemble takes the median of Random Forest, Extra Trees, CatBoost, XGBoost, a neural network, LightGBM and corrected LightGBM. Training dates for each teacher exclude the dates being predicted, while feature preparation is shared inside each outer training partition. Strong smoothing pairs a 50/50 midpoint of V6 and the median with the median itself. That gives the teacher 75% of each pair's mean. Using only teacher estimates improved development by just 1.43%.
4. **More data can hurt.** Oversampling rare destinations worsened average relative RMSE by 32.97%. With the LightGBM and ridge stack for rare routes the increase was 36.97%. Weather jitter, month reassignment, route interpolation, raw plus repaired rows, V3 plus V6, imputation blends and confidence filters all trailed the winner. The experiments measure their impact, without identifying a unique causal explanation.
5. **Large errors remain.** On 22 observed long flights XGBoost core had RMSE 19.58 vs V6's 17.78. On 134 restored long routes the order reversed, 22.92 vs 23.25. For flight ID 7509, LGA to DEN, the recorded 285 minutes exceeded XGBoost core's estimate by 66.1. For ID 1902, JFK to LAX, the recorded 406 exceeded the estimate by 63.5. We have no independent evidence that those labels are wrong and did not edit validation labels. See results/largest_errors.csv.

## Reconstruction risk

We hid 255 plausible single-flight durations in development by setting them to zero and audited only the original IDs. This tests one type of damage. The organizers evaluate hidden poisoned cells across the data.

| Candidate | Inputs | Original durations changed vs raw | Masked RMSE | Exact recoveries |
|---|---:|---:|---:|---:|
| XGBoost core | 15 | 8,384 | 13.400 | 8 / 255 |
| Strong smoothing | 10 | 10,683 | 12.718 | 0 / 255 |
| Ensemble small V3 | 10 | 1,906 | 13.710 | 11 / 255 |

Fractional estimates rarely match integer labels exactly. Dropped columns may also affect reconstruction. Keep V3 as a fallback. Confirm the current participant guide permits generated rows and estimated labels before uploading. The supplied announcement allows added rows with fresh IDs. Only the last submission is ranked, and the team shares two successful daily submissions.

## Reproduce from the project root

Use Python 3.12. The cloud verification used Linux x86-64 and one numerical thread per process. For Windows PowerShell, create an environment and call its interpreter directly.

```powershell
py -3.12 -m venv .venv-v7
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
.\.venv-v7\Scripts\python.exe -m pip install -r research_v7/requirements.txt
.\.venv-v7\Scripts\python.exe -m research_v7.build "XGBoost core"
Get-FileHash research_v7/builds/xgboost-core/cleaned_train.csv -Algorithm SHA256
```

For Linux, run these commands from the extracted project root.

```bash
python3.12 -m venv .venv-v7
source .venv-v7/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install -r research_v7/requirements.txt
python -m research_v7.build "XGBoost core"
sha256sum research_v7/builds/xgboost-core/cleaned_train.csv
```

The XGBoost core build writes `research_v7/builds/xgboost-core/submission.zip`. Its sole member must be cleaned_train.csv with SHA-256 `01e67f9a23aa16b510f63393e72cf4d2622de17fa863dd34679ef46ea0b3e5c5`. Compare CSV bytes, as ZIP timestamps may change. The three CSVs reproduced byte for byte from clean project copies in the same cloud environment. Other platforms may vary. The default build with no name selects the reserved-date winner, XGBoost core. Always specify the desired method explicitly.

To repeat all experiments in an activated environment, run the following. The replay writes into research_v7/results. Use a fresh project copy to keep the archived results intact.

```bash
python -m research_v7.run control
python -m research_v7.run teachers
python -m research_v7.run combined
python -m research_v7.run weighting
python -m research_v7.run refine
python -m research_v7.score development
python -m research_v7.review development
python -m research_v7.lock
python -m research_v7.run reserve
python -m research_v7.score reserve
python -m research_v7.review reserve
python -m research_v7.audit
python -m research_v7.repeat
python -m research_v7.build "XGBoost core"
python -m research_v7.build "Strong smoothing"
python -m research_v7.build "Ensemble small V3"
python -m research_v7.inspect_results
python -m unittest research_v7.test_v7 -v
```

Open [the executed notebook](07_v7_augmentation.ipynb) to explore the saved predictions and comparisons. The full tables are in [development_comparison.csv](results/development_comparison.csv), [reserve_comparison.csv](results/reserve_comparison.csv), [repeat.csv](results/repeat.csv) and [mask.csv](results/mask.csv). The metrics files also include median error, bias, P90, P95, P99, fraction above 30 minutes and mean of the largest 5% of absolute errors.
