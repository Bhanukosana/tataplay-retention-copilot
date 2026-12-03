"""Shared feature code. Part B uses it to train the model, and copilot.py (Part D) imports the SAME
function to re-score a single subscriber, so training and scoring can never drift apart."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAP = pd.Timestamp("2026-03-31")          # the observation window ends here

NUM_COLS = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
            "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
            "n_success_6m", "n_failed_6m", "recency_days"]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM_COLS + CAT_COLS
LEAK_COLS = ["closure_request_logged", "next_cycle_recharge_inr"]   # NOT known at prediction time


def add_recharge_features(subs, rech):
    """Add n_success_6m, n_failed_6m and recency_days to a subscribers table, computed from the
    recharges table as of 2026-03-31. Subscribers with no recharge rows get 0 for both counts;
    recency_days stays missing (NaN) if the subscriber has no successful recharge."""
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAP]
    ok = r[r["status"] == "success"]
    bad = r[r["status"] == "failed"]
    out = subs.copy()
    out["n_success_6m"] = out["subscriber_id"].map(ok.groupby("subscriber_id").size()).fillna(0).astype(int)
    out["n_failed_6m"] = out["subscriber_id"].map(bad.groupby("subscriber_id").size()).fillna(0).astype(int)
    last_ok = ok.groupby("subscriber_id")["recharge_date"].max().reindex(out["subscriber_id"])
    last_ok = pd.to_datetime(pd.Series(last_ok.values, index=out.index))      # same row order as `out`, NaT where none
    out["recency_days"] = (SNAP - last_ok).dt.days          # NaN where there is no successful recharge
    return out


def load_model_table():
    """Read the clean Part A files and return the full modelling table (one row per subscriber)."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    return add_recharge_features(subs, rech)


def make_splits(df):
    """Split into train / validation / test with the exact settings in the brief.
    Step 1: hold out 20% as TEST (stratified, seed 42). Step 2: split the remaining 80% into
    train (75%) and validation (25%). Result: 1440 / 480 / 480 rows."""
    rest, test = train_test_split(df, test_size=0.2, stratify=df["churned"], random_state=42)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest["churned"], random_state=42)
    return train, val, test


def make_preprocessor(num_cols=None, cat_cols=None):
    """One ColumnTransformer for every model. Numeric: median imputer then scaler.
    Categorical: most-frequent imputer then one-hot encoder (unseen categories are ignored).
    It is always fitted on TRAINING rows only, because every model is a Pipeline that contains it."""
    num_cols = NUM_COLS if num_cols is None else num_cols
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])
