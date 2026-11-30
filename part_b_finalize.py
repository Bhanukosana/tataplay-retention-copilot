"""Part B, task 7: explain, persist and score."""
import json

import joblib
import numpy as np
import pandas as pd

from features import FEATURES, load_model_table, make_splits

df = load_model_table()
train, val, test = make_splits(df)
models = joblib.load("outputs/tuned_models.joblib")
choice = json.load(open("outputs/threshold_choice.json"))
selected = choice["selected"]
threshold = choice["chosen"][selected]["threshold"]

# ---------------------------------------------------------------- (a) explain the models
rf = models["random_forest"]
names = rf.named_steps["prep"].get_feature_names_out()
importance = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
print("Top 5 random-forest features (feature_importances_)")
print(importance.head(5).round(3).to_string())

lr = models["logistic_regression"]
coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
print("\nLogistic-regression coefficients (numeric features are scaled, so sizes are comparable)")
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days", "num__monthly_recharge_inr"]:
    print(f"  {f:<28} {coef[f]:+.3f}")

# ---------------------------------------------------------------- (b) save, reload, prove identical predictions
final = models[selected]
joblib.dump(final, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
p_original = final.predict_proba(test[FEATURES])[:, 1]
p_reloaded = reloaded.predict_proba(test[FEATURES])[:, 1]
same_proba = np.array_equal(p_original, p_reloaded)
same_label = np.array_equal((p_original >= threshold).astype(int), (p_reloaded >= threshold).astype(int))
print(f"\nSaved the selected model ({selected}) to outputs/churn_model.joblib")
print("reloaded model gives identical test probabilities:", same_proba)
print(f"reloaded model gives identical alerts at threshold {threshold:.2f}:", same_label)
assert same_proba and same_label

# ---------------------------------------------------------------- (c) test_scores.csv
scores = pd.DataFrame({"subscriber_id": test["subscriber_id"].values,
                       "churn_probability": p_reloaded,
                       "churned": test["churned"].values})
scores.to_csv("outputs/test_scores.csv", index=False)
print("\nwrote outputs/test_scores.csv:", scores.shape, "columns:", list(scores.columns))
print(scores.head(3).to_string(index=False))
