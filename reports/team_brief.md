# Mishti Baklava · 8 p.m. team briefing

**Decision for tonight** — start with the median candidate for a clean test set. Keep the mileage stress test as a warning. Wait for actual Codabench results before choosing a final submission.

### One-minute update

We train the same LightGBM model as every other team. Our job is to recover original flight data while preserving IDs. We found 10,000 distinct scheduled flight identities in 10,684 rows. We kept every row and held copies of the same flight together in validation. On 670 held-out flights with plausible recorded values, average error fell from 45.40 to 8.88 minutes. The random forest imputer offered no clear benefit over a simple median. The result depends heavily on whether the test distances are reliable. We still need the official evaluation.

### What we changed and why

- **Airports.** Manual formatting rules handle mixed case, whitespace, punctuation and an extra repeated letter. Use airport profiles for names and geography. Leave 15 missing origins and 25 unknown destinations unresolved where more than one answer fits.
- **Distance.** The same endpoints repeatedly give the same distance. All 970 independently checkable, partially hidden destinations with a surviving latitude or longitude differed by exactly +706 or −706 miles from reference routes. Use the airport profile, endpoints and unambiguous reverse lookups. The candidate changes 6,264 mileage cells.
- **Flight time.** In 228 groups the copies disagree. We restored 456 shifted labels from matching records with intact data blocks. Separately, we estimated 32 zeros, 75 durations over 1,400 minutes and 107 implausibly long short-haul durations using destination medians. A long flight to Hawaii can be legitimate.
- **Restraint.** Preserve all 37 columns and IDs. Keep uncertain aircraft and weather gaps unless there is evidence from matching copies. No external data or extra columns. Only the optional experiment uses a random forest.

### Local evidence

Five grouped folds, 30 fits of the official model. Training repairs use only training-fold records. Validation values stay as recorded. All numbers below are **minutes, lower is better**.

| Training data | Observed MAE | Observed RMSE | All raw MAE | All raw RMSE |
|---|---:|---:|---:|---:|
| Unchanged | 45.40 | 78.04 | 58.67 | 173.19 |
| Text only | 61.96 | 104.19 | 59.92 | 174.06 |
| Route, metadata and sibling repairs | 43.32 | 74.09 | 119.48 | 226.83 |
| Plus median estimates | **8.88** | **12.33** | 136.37 | 253.58 |
| Plus forest estimates instead | 8.89 | 12.33 | 136.89 | 254.74 |
| Median with mileage column omitted | 9.48 | 13.73 | 42.91 | 173.56 |

**MAE** gives average absolute error. **RMSE** penalizes large misses more strongly. The 670-flight subset selects plausible labels and observed features, so it can be optimistic. Excluding all repeated flights leaves 332, with MAE falling from 44.49 to 9.94. On all raw rows the median pipeline performs worse. A major reason is that the frozen model learns to trust mileage, yet 4,831 validation distances are still in damaged bands. Their MAE with the median pipeline is 223.60, falling to 11.52 when mileage is omitted. Neither local view represents a leaderboard result.

**Reconstruction accuracy** rewards exact matches on poisoned cells. In separate masking trials on the same 133 observed flights, our mileage lookup recovered 133 values exactly. Median and forest recovered only 5 and 4 durations exactly. Their estimation MAEs were 10.99 and 10.68 minutes. These trials cannot establish official recovery accuracy. No score threshold or ranking weights were given in the announcement.

### Divide the work

1. **Data reviewer** — inspect the 40 ambiguous airports and the 214 estimated durations in the notebook and change log. Challenge weak route evidence. Avoid forcing a correction to increase coverage.
2. **Reproduction and evaluation reviewer** — follow the [README](../README.md) from a fresh clone, compare the hash, confirm rules on auxiliary imputation, and record each official submission with its commit, checksum and three scores.
3. **Together** — compare the public baseline and candidate under the team organization. Only two successful submissions per day are shared by the team. Only the last is ranked. Reserve time to restore the preferred version by **20 January 2027, 23:59 Rome time**. Private results follow on 21 January. Submit the two-page report and reproducible [repository](https://github.com/nafismam/DIQ-Challenge-) by 23 January. Update the README if the selected pipeline changes.
