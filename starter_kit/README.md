# Starting kit — Dirty Data, Clean Models

- `frozen_model.py`: the exact model used on the server. `train_and_predict(train_df, test_df, target)`.
- `requirements.txt`: the exact versions used on the server.
- `make_submission.py`: zips your `cleaned_train.csv` into `submission.zip`.

```bash
pip install -r requirements.txt
python your_pipeline.py --in train.csv --out cleaned_train.csv
python make_submission.py cleaned_train.csv
```

Keep the `ID` column in `cleaned_train.csv`: it is mandatory (see the Data page). `frozen_model.py` ignores it.

Remember: local validation on dirty data is not the clean test set.
