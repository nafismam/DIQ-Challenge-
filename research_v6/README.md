# V6 · Reduce large flight-duration errors

**Blend 30 features is the lead candidate for a public trial.** It reduced RMSE on all six development comparisons and both reserved-date views. The improvement on the larger reserve view was very small. We expect considerable uncertainty when extrapolating to the public leaderboard.

The supplied public V3 RMSE is 10.539. The target of 9.50 requires a 9.86% decrease. The local validation below has a different error scale and target population from the competition.

| Evaluation | Records | V3 RMSE | V6 RMSE | V3 MAE | V6 MAE |
|---|---:|---:|---:|---:|---:|
| Development plausible flights, mean of three splits | 517 per split | 11.895 | 11.683 | 8.461 | 8.399 |
| Reserved plausible flights | 153 | 14.663 | 14.051 | 10.090 | 10.040 |
| Reserved restored mileage | 1,053 | 14.554 | 14.541 | 10.194 | 10.148 |

On 153 reserved plausible records, mean absolute error among the worst 5% fell from 43.936 to 39.598 minutes. P95 rose from 27.770 to 28.509 minutes. The largest misses shrank even while the 95th percentile worsened. Short-route RMSE rose from 6.093 to 6.271. Long-route RMSE fell from 20.147 to 19.078. The fixed-prediction 95% date-cluster interval for the overall RMSE difference was −1.397 to +0.190 minutes. On the larger restored-mileage view the interval was −0.262 to +0.214.

## What went into the new table

V1 contributes airport and sibling repair. V2 defines the compact feature control. V3 provides the destination cap and local weather estimates. V4 motivates the 30-feature set that restores carrier and aircraft information while excluding exact scheduling and identifiers. V5 motivates the deletion controls and emphasis on larger errors.

Blend 30 features uses two proposed duration values for each eligible singleton. The first is the V3 capped time. The second pulls the repaired observation 40% toward a regularized regression estimate, with the disagreement limited to 45 minutes. Round the average of these values to the nearest minute. Obvious impossible durations get the mean of the V3 weather estimate and the regression estimate. Repeated flights retain their V3 times. The cleaner cross-fits the regression by whole dates inside each training fold.

This changes 8,384 raw durations, including inherited repairs. The median change among edited rows is two minutes. It changes 7,701 times relative to V3, all on singletons. Some may already have been correct. Official reconstruction accuracy is unknown. A trial should compare all three recorded competition metrics. The second option, Shrink with aircraft, keeps 24 features and applies the 40% adjustment directly. Its reserved RMSE is 14.200 on observed flights and 14.563 on restored mileage.

The synthetic check hid 250 plausible single-flight labels. V3 recovered 8 exactly with 12.945 RMSE. The blended imputation recovered 15 with 12.833 RMSE. Its MAE rose from 9.088 to 9.140. That masking test measures only the imputation step. It cannot assess how widespread small edits affect the official Reconstruction Accuracy.

## Comparison design

Reserve 2,397 rows by the fixed calendar-date rule in run.py. Development uses three-fold flight grouping twice, and three-fold date grouping once. The evaluation views use the original V3 observed filter and an alternate view with training-derived route mileage. Actual unseen routes can differ. The dates are new to V6 selection. Earlier versions used this dataset.

The initial screen compared 16 configurations including controls. A second round added five variants using different schedule and aircraft subsets and different mixtures of capped and shrunk times. Selection used average percentage RMSE change across all six development comparisons. We locked the two strongest candidates on that measure plus the hybrid imputation control before evaluating the reserve. The 189 development fits and five reserve fits all use the unchanged official model. The uncertainty calculation resamples whole dates using fixed paired predictions and does not model retraining or selection uncertainty.

Metrics include RMSE, MAE, median absolute error, P90, P95, signed bias, counts above 30 minutes and the worst 5% mean and share of squared error. The route and largest-error CSVs record individual cases. For instance, for EWR–DFW flight ID 10448, prediction dropped from 221.53 to 211.03 minutes against 162 observed. For JFK–BNA ID 6750, it fell from 119.25 to 118.47 against 157 observed.

## Reproduce the build

Use Python 3.12 from the extracted project root. With the environment activated, run

```bash
python -m pip install -r requirements-dev.txt
python -m research_v6.build "Blend 30 features"
python -m research_v6.build "Shrink with aircraft"
python -m unittest research_v6.test_v6
```

The two generated ZIPs are in research_v6/builds. They contain only cleaned_train.csv. The manifest records verified SHA-256 values for the extracted CSVs. ZIP timestamps may differ. The automated tests independently rebuilt both files from a clean copy of commit aeb3aef and checked the reported hashes and the V3 control.

For the full local replay, use

```bash
python -m research_v6.run development
python -m research_v6.metrics development
python -m research_v6.run reserve
python -m research_v6.metrics reserve
python -m research_v6.mask
python -m research_v6.route_review development
python -m research_v6.route_review reserve
```

The development command runs all 21 variants. The optional followup stage repeats just the five added configurations. Open 06_v6_investigation.ipynb to read the executed comparison or regenerate its figures from saved predictions. Before using a candidate for final grading, include the exact build command and dependencies in the grading repository.
