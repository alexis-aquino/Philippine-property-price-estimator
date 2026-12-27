"""Train and honestly evaluate the Metro Manila condo price model.

Run:  python train_model.py
Saves model.pkl, which holds the model and its test results for app.py.
"""

import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from property_features import (
    CATEGORICAL, NUMERIC, add_listing_columns, build_features, listing_groups,
)

DATA_FILE = "lamudi_modeling_ready.csv"
MODEL_FILE = "model.pkl"
SEED = 42


def make_model():
    # Encoding is inside the pipeline, so it only ever learns from training rows.
    encode = ColumnTransformer([
        ("place", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                min_frequency=5, sparse_output=False), CATEGORICAL),
        ("numbers", "passthrough", NUMERIC),
    ])
    return Pipeline([
        ("encode", encode),
        ("model", GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=5, random_state=SEED)),
    ])


def score(actual_price, predicted_price):
    error = np.abs(predicted_price - actual_price)
    return {
        "r2_log": r2_score(np.log(actual_price), np.log(predicted_price)),
        "r2_peso": r2_score(actual_price, predicted_price),
        "mae": mean_absolute_error(actual_price, predicted_price),
        "median_error": float(np.median(error)),
        "median_pct_error": float(np.median(error / actual_price)),
    }


def city_rate_baseline(train, test):
    """Simple rule to beat: floor area x the city's median price per sqm."""
    rate = (train["price"] / train["floor_area"]).groupby(train["city"]).median()
    overall = (train["price"] / train["floor_area"]).median()
    return (test["city"].map(rate).fillna(overall) * test["floor_area"]).to_numpy()


def train(data_file=DATA_FILE, model_file=MODEL_FILE):
    df = add_listing_columns(pd.read_csv(data_file))
    X, y, groups = build_features(df), np.log(df["price"]), listing_groups(df)

    # Repeated ads of the same unit stay together, never in both train and test.
    train_i, test_i = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))

    # Cross-validation on the training part only.
    cv = GroupKFold(5).split(X.iloc[train_i], y.iloc[train_i], groups[train_i])
    cv_log = cross_val_predict(make_model(), X.iloc[train_i], y.iloc[train_i], cv=list(cv))
    ratio = np.exp(y.iloc[train_i] - cv_log)  # actual / predicted

    model = make_model().fit(X.iloc[train_i], y.iloc[train_i])
    test_price = df["price"].iloc[test_i].to_numpy()
    test_pred = np.exp(model.predict(X.iloc[test_i]))
    low, high = np.quantile(ratio, [0.10, 0.90])

    importance = permutation_importance(
        model, X.iloc[test_i], y.iloc[test_i], n_repeats=10, random_state=SEED)

    bundle = {
        # The saved model is refitted on every listing after testing.
        "model": make_model().fit(X, y),
        "test": score(test_price, test_pred),
        "cv": score(df["price"].iloc[train_i].to_numpy(), np.exp(cv_log)),
        "baseline": score(test_price, city_rate_baseline(df.iloc[train_i], df.iloc[test_i])),
        "range": (float(low), float(high)),
        "range_coverage": float(np.mean(
            (test_price >= test_pred * low) & (test_price <= test_pred * high))),
        "importance": pd.Series(importance.importances_mean, X.columns)
                        .sort_values(ascending=False),
        "n_train": len(train_i), "n_test": len(test_i), "n_units": len(set(groups)),
    }
    with open(model_file, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


if __name__ == "__main__":
    b = train()
    print(f"{b['n_train']} training ads, {b['n_test']} test ads, {b['n_units']} distinct units\n")
    for name in ("baseline", "cv", "test"):
        s = b[name]
        print(f"{name:9s} R2 (log) {s['r2_log']:.3f} | R2 (peso) {s['r2_peso']:.3f} | "
              f"mean error PHP {s['mae']:,.0f} | median error PHP {s['median_error']:,.0f} "
              f"({s['median_pct_error']:.1%})")
    print(f"\n80% range: {b['range'][0]:.2f}x to {b['range'][1]:.2f}x of the estimate; "
          f"covered {b['range_coverage']:.0%} of test prices")
    print("\nMost important inputs (permutation importance):")
    print(b["importance"].head(8).round(3).to_string())
    print(f"\nSaved {MODEL_FILE}")
