"""Part B, task 5: tune with cross-validation.
GridSearchCV uses the TRAINING rows only. 5-fold stratified CV, scoring = F1 of the churn class.
The two tuned pipelines are saved to outputs/tuned_models.joblib so tasks 6 and 7 can reuse them."""
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from features import FEATURES, load_model_table, make_preprocessor, make_splits

os.makedirs("outputs", exist_ok=True)
df = load_model_table()
train, val, test = make_splits(df)              # validation and test are not used here
X_tr, y_tr = train[FEATURES], train["churned"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def pipe(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def tune(name, pipeline, grid):
    gs = GridSearchCV(pipeline, grid, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_tr, y_tr)
    combos = len(gs.cv_results_["params"])
    best = gs.best_index_
    mean_f1 = gs.cv_results_["mean_test_score"][best]
    std_f1 = gs.cv_results_["std_test_score"][best]
    print(f"\n===== {name} =====")
    print(f"combinations = {combos}   model fits = {combos} x 5 folds = {combos * 5}")
    print("best parameters:", {k.replace('model__', ''): v for k, v in gs.best_params_.items()})
    print(f"best mean CV F1 = {mean_f1:.3f}   (std across folds = {std_f1:.3f})")
    return gs


# ---------------------------------------------------------------- logistic regression
lr_gs = tune("Logistic regression", pipe(LogisticRegression(max_iter=1000)),
             {"model__C": [0.01, 0.1, 1, 10, 100]})
table = pd.DataFrame({"C": [p["model__C"] for p in lr_gs.cv_results_["params"]],
                      "mean_CV_F1": lr_gs.cv_results_["mean_test_score"].round(3),
                      "std": lr_gs.cv_results_["std_test_score"].round(3)})
print(table.to_string(index=False))

# ---------------------------------------------------------------- random forest
rf_gs = tune("Random forest", pipe(RandomForestClassifier(random_state=42)),
             {"model__n_estimators": [50, 100, 150],
              "model__max_depth": [3, 4, 5, 6, 8],
              "model__max_features": [3, 4, 5]})
res = pd.DataFrame(rf_gs.cv_results_["params"])
res.columns = [c.replace("model__", "") for c in res.columns]
res["mean_CV_F1"] = rf_gs.cv_results_["mean_test_score"].round(3)
res["std"] = rf_gs.cv_results_["std_test_score"].round(3)
print("\ntop 5 random-forest combinations by mean CV F1:")
print(res.sort_values("mean_CV_F1", ascending=False).head(5).to_string(index=False))

# ---------------------------------------------------------------- save the tuned pipelines (already refit on all training rows)
joblib.dump({"logistic_regression": lr_gs.best_estimator_, "random_forest": rf_gs.best_estimator_},
            "outputs/tuned_models.joblib")
print("\nsaved outputs/tuned_models.joblib")
