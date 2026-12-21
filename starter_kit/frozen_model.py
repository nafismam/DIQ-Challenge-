"""
Frozen model for "Dirty Data, Clean Models".

The SAME file is used by the Codabench scoring program and given to
participants in the starting kit, so they can test locally.

If you already have your own frozen_model.py, replace the body of
train_and_predict() but keep its signature: the scoring program calls
    train_and_predict(train_df, test_df, target) -> np.ndarray
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

# Fixed hyper-parameters. deterministic + single thread + fixed seed make
# the same CSV always give the same score (needed for the reproducibility check).
PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    subsample=1.0,
    colsample_bytree=1.0,
    random_state=42,
    n_jobs=1,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)


def _align_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Types are decided by the TRAINING data the team submits.

    - numeric columns stay numeric (test values coerced to numbers);
    - any non-numeric column becomes a pandas 'category'; test values that
      never appear in the training data become NaN.
    """
    X_train = X_train.copy()
    X_test = X_test.copy()
    for col in X_train.columns:
        if pd.api.types.is_bool_dtype(X_train[col]):
            X_train[col] = X_train[col].astype(int)
            X_test[col] = pd.to_numeric(X_test[col], errors="coerce")
        elif pd.api.types.is_numeric_dtype(X_train[col]):
            X_test[col] = pd.to_numeric(X_test[col], errors="coerce")
        else:
            train_cat = X_train[col].astype(str).where(X_train[col].notna())
            cats = pd.Index(sorted(train_cat.dropna().unique()))
            X_train[col] = pd.Categorical(train_cat, categories=cats)
            test_cat = X_test[col].astype(str).where(X_test[col].notna())
            X_test[col] = pd.Categorical(test_cat, categories=cats)
    return X_train, X_test


ID_COLUMN = "ID"  # row identifier: used only for the Reconstruction Accuracy, never a feature


def train_and_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, target: str) -> np.ndarray:
    feature_cols = [c for c in train_df.columns if c not in (target, ID_COLUMN)]
    X_train, X_test = _align_features(train_df[feature_cols], test_df[feature_cols])
    y_train = train_df[target].astype(float).to_numpy()

    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(X_train, y_train)
    return model.predict(X_test)
