"""Part C, task 3: collinearity, and a spend model with Ridge and Lasso.
Goal: predict next_cycle_recharge_inr (the amount a subscriber recharges next cycle).
It is only known for subscribers who stayed (churned = 0), so the model is trained on them."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")

# ================================================================ (a) collinearity
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print("(a) correlation matrix\n")
print(corr.round(3).to_string())
print("\npairs with |correlation| above 0.9:")
for i, a in enumerate(VIEW):
    for b in VIEW[i + 1:]:
        if abs(corr.loc[a, b]) > 0.9:
            print(f"  {a} - {b}: {corr.loc[a, b]:.3f}")

# ================================================================ (b) three spend models
FEATS = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stayed = subs[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(stayed[FEATS], stayed["next_cycle_recharge_inr"],
                                                    test_size=0.2, random_state=42)
print(f"\n(b) subscribers with churned = 0: {len(stayed)}  ->  train {len(X_train)} rows, test {len(X_test)} rows")

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def make(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def test_scores(pipe):
    pred = pipe.predict(X_test)
    return (r2_score(y_test, pred), mean_absolute_error(y_test, pred), np.sqrt(mean_squared_error(y_test, pred)))


results = []
fitted = {}

lin = make(LinearRegression()).fit(X_train, y_train)
cv_r2 = cross_val_score(make(LinearRegression()), X_train, y_train, cv=5, scoring="r2").mean()
fitted["Linear regression"] = lin
results.append(("Linear regression", "none", cv_r2, *test_scores(lin)))

for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    gs = GridSearchCV(make(model), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
    fitted[name] = gs.best_estimator_
    results.append((name, gs.best_params_["model__alpha"], gs.best_score_, *test_scores(gs.best_estimator_)))

table = pd.DataFrame(results, columns=["model", "best_alpha", "CV_R2", "test_R2", "test_MAE", "test_RMSE"])
print()
print(table.round({"CV_R2": 4, "test_R2": 4, "test_MAE": 2, "test_RMSE": 2}).to_string(index=False))

# the Ridge pipeline is saved because task 4 (revenue at risk) uses it
joblib.dump(fitted["Ridge"], "outputs/spend_model_ridge.joblib")

# ================================================================ (c) Lasso removes features
coef = pd.Series(fitted["Lasso"].named_steps["model"].coef_, index=FEATS)
print("\n(c) Lasso coefficients (on standardised features)")
print(coef.round(3).to_string())
print("coefficients exactly zero:", list(coef.index[coef == 0]))

# ================================================================ (d) stability of coefficients
print("\n(d) stability: coefficient of hours_watched_per_week on five random 80% subsamples of the training rows")
hours_idx = FEATS.index("hours_watched_per_week")
lin_coefs, ridge_coefs = [], []
for k in range(5):
    sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[sample.index]
    lin_coefs.append(make(LinearRegression()).fit(sample, y_sample).named_steps["model"].coef_[hours_idx])
    ridge_coefs.append(make(Ridge(alpha=30)).fit(sample, y_sample).named_steps["model"].coef_[hours_idx])
stab = pd.DataFrame({"subsample_k": range(5), "LinearRegression": np.round(lin_coefs, 3), "Ridge(alpha=30)": np.round(ridge_coefs, 3)})
print(stab.to_string(index=False))
print(f"population std (ddof=0): linear regression = {np.std(lin_coefs):.2f}   Ridge = {np.std(ridge_coefs):.2f}")
print(f"sample std     (ddof=1): linear regression = {np.std(lin_coefs, ddof=1):.2f}   Ridge = {np.std(ridge_coefs, ddof=1):.2f}")
