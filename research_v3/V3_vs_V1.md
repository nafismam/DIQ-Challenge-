# V3 compared with V1

**Mishti Baklava · Polimi DIQ Challenge · Local results**

V3 Capped had the lowest average prediction errors of the finalists on 670 plausible records under both ways of splitting the data. Compared with V1, **RMSE fell by 1.71% when holding out flights and 6.69% when holding out dates**. The first result was consistent across the five folds, but small enough that sampling variation could explain it. The second depended more on which dates we held out.

V3 Capped is our strongest local experiment. V3 Weather is the safer option if we want to leave potentially genuine long and short flight times untouched. Neither has a Codabench score yet.

## Where did prediction improve?

The same official LightGBM model trained on each version. All errors are in minutes and lower is better. RMSE gives large mistakes extra weight. MAE is the average size of a mistake.

| Training data | Flight RMSE | Flight MAE | Date RMSE | Date MAE |
|---|---:|---:|---:|---:|
| V1 | 12.3253 | 8.8799 | 14.3700 | 9.5044 |
| V2 Compact | 12.2763 | 8.6746 | 13.8217 | 9.2926 |
| V3 Weather | 12.1408 | 8.6852 | 13.6403 | 9.2443 |
| **V3 Capped** | **12.1148** | **8.5977** | **13.4080** | **8.9928** |

- **Flight holdout** keeps every copy of the same flight in one fold. V3 Capped lowered RMSE by 0.2105 minutes and MAE by 0.2822 minutes versus V1. It won on RMSE in five of five folds and reduced absolute error for 355 of 670 flights.
- **Date holdout** keeps all departures on a calendar date together. V3 Capped lowered RMSE by 0.9620 minutes and MAE by 0.5116 minutes versus V1. It won in four of five folds and reduced absolute error for 368 flights. In the losing fold RMSE rose by 0.342 minutes. This split does not simulate forecasting future dates.
- **What V3 added beyond V2** was a further RMSE reduction of 0.1615 minutes by flight and 0.4136 by date for Capped. Weather alone slightly worsened flight MAE versus V2, by 0.0106 minutes.

### Which records benefited?

These are flight-holdout RMSE values. The first two groups make up the main 670. The last two are separate sensitivity checks with different inputs.

| Evaluation group | Records | V1 | V3 Weather | V3 Capped |
|---|---:|---:|---:|---:|
| One intact record from each repeated flight | 338 | 10.5848 | **10.0812** | 10.2686 |
| Flights appearing once | 332 | 13.8748 | 13.9283 | **13.7419** |
| Missing departure airport, plausible time | 1,942 | 14.0611 | **13.9753** | 13.9944 |
| Damaged distance replaced from training routes | 4,754 | 14.3546 | **14.2766** | 14.3117 |

Weather did worse than V1 for single flights. Capped beat V1 on every group shown, though its advantage nearly vanished on the larger distance check. On those 4,754 records V2 Compact also beat Capped with 14.2845. We cannot assume the same winner for every test population.

## What changed in the data?

1. **Keep the V1 repairs.** Normalize airport text, recover route distances and airport details from consistent records, and correct 456 times using a matching copy with a 20-minute discrepancy. V1 also replaces 214 implausible durations using a destination median.
2. **Carry forward V2 Compact.** Use carrier and flight number evidence to estimate 27 ambiguous airport endpoints. Drop 14 exact schedule, aircraft, carrier and related fields after cleaning. The result keeps 10,684 IDs, 21 model inputs, the ID and the target. V1 had 35 model inputs.
3. **V3 Weather revisits the 214 estimates.** Give more weight to distinct flights to the same destination with similar departure temperature and wind speed. Favor a matching origin. Give the median the weight of five flights to reduce the effect of one unusual neighbor. This changed 159 estimates relative to V2. In a separate check we hid 332 observed durations. Flight-holdout MAE for filling them fell from 10.59 to 9.99 minutes. Exact matches rose from 7 to 15. This only tests the estimation rule.
4. **V3 Capped adds two changes.** Restore 29 missing wind readings where a damaged copy contained a zero and all intact copies lacked that reading. Then limit unusually short or long durations for destinations with at least 20 distinct usable flights. Use the destination median plus or minus 1.5 times a robust estimate of spread, with a distance-based minimum spread. Protect repeated flights and the 214 estimates. This changes **1,236 additional durations** by a median of 5 minutes and a maximum of 75 minutes. Some may have been genuine. Capping is a prediction experiment, and these edits are unverified.

## What did we rule out?

Removing all 214 suspect rows raised V1 flight RMSE from 12.325 to 12.524. Removing weather raised the V2 airport-repair baseline from 12.383 to 13.809. A separate tree model used only to adjust noisy training durations reached 12.138 with light smoothing and 12.297 with stronger smoothing on Compact. The official scorer stayed unchanged.

## How confident are we?

Each simulated training fold learned its own cleaning rules before scoring its held-out rows. The 670 plausible observations are a selected sample of dirty data. Half come from repeated flights. Both splits reuse them and we tried several alternatives. Neither split gives independent confirmation.

We resampled whole dates 3,000 times using paired predictions. For Capped minus V1, the approximate 95% RMSE interval was **−0.656 to +0.277** minutes by flight and **−1.904 to −0.167** by date. Negative favors Capped. These intervals omit uncertainty from selecting among experiments and retraining.

The team's public screenshot showed V1 at **10.7903 RMSE, 7.6427 MAE and 81.09% reconstruction**. The leader had **9.8294 RMSE**. Matching that snapshot requires an 8.91% public RMSE reduction. The local improvements cannot be subtracted from the public score. Only Codabench knows the true poisoned cells, the effect of omitted columns on reconstruction, and the private ranking.

## Team decision and reproduction

If prioritizing RMSE, test Capped first with a team submission slot still available to restore a previous version. Log all three official metrics. If protecting plausible times takes priority, use Weather. Coordinate the team's two successful uploads per day. Only the last submission is ranked.

The [notebook](03_v3_investigation.ipynb) shows individual edits and fold results. The [README](README.md) lists the build commands and CSV checksums. The [final score table](results/final_scores.csv) contains all evaluation groups. Before relying on a version for grading, include its exact pipeline, pinned dependencies and rebuild command in the grading repository.
