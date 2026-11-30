"""Part B, task 3: preprocessing without leakage.
The ColumnTransformer is fitted on the TRAINING rows only. Validation rows are only transformed."""
import numpy as np

from features import FEATURES, NUM_COLS, load_model_table, make_preprocessor, make_splits

df = load_model_table()
train, val, test = make_splits(df)

prep = make_preprocessor()
prep.fit(train[FEATURES])                      # learns medians, means, std-devs and category lists from train only

X_train = prep.transform(train[FEATURES])
X_val = prep.transform(val[FEATURES])
if hasattr(X_train, "toarray"):                # one-hot output can be stored as a sparse matrix
    X_train, X_val = X_train.toarray(), X_val.toarray()

# ---- 1. output columns
names = prep.get_feature_names_out()
print("number of output columns:", X_train.shape[1])
print("  numeric columns        :", sum(n.startswith("num__") for n in names))
print("  one-hot (category) cols:", sum(n.startswith("cat__") for n in names))

# ---- 2. what the imputer and scaler learned
num_pipe = prep.named_transformers_["num"]
learned_median_age = num_pipe.named_steps["impute"].statistics_[NUM_COLS.index("age")]
learned_mean_tenure = num_pipe.named_steps["scale"].mean_[NUM_COLS.index("tenure_months")]
print(f"\nmedian age learned by the imputer (train rows only): {learned_median_age:.1f}")
print(f"mean tenure_months learned by the scaler (train rows): {learned_mean_tenure:.2f}")
print(f"mean tenure_months on the full data (all 2,400 rows) : {df['tenure_months'].mean():.2f}")

# ---- 3. no missing value remains after the transform
print("\nmissing values left after transform: train =", int(np.isnan(X_train).sum()),
      "| validation =", int(np.isnan(X_val).sum()))
assert not np.isnan(X_train).any() and not np.isnan(X_val).any()
print("raw train missing values before transform:",
      int(train[FEATURES].isna().sum().sum()), "(age, payment_mode, recency_days)")
