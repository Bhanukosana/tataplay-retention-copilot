"""Part B, task 4: baseline, simple models, and overfitting. Everything is scored on the VALIDATION set."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import FEATURES, load_model_table, make_preprocessor, make_splits

df = load_model_table()
train, val, test = make_splits(df)              # test is not used in this script
X_tr, y_tr = train[FEATURES], train["churned"]
X_va, y_va = val[FEATURES], val["churned"]


def pipe(model):
    """Every model is a Pipeline that contains the preprocessor, so it is fitted on training rows only."""
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


# ---------------------------------------------------------------- 1. majority-class baseline
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
p = base.predict(X_va)
print("Majority-class baseline (always 'stays')")
print(f"  accuracy = {accuracy_score(y_va, p):.3f}   churn-class F1 = {f1_score(y_va, p, zero_division=0):.3f}")

# ---------------------------------------------------------------- 2. logistic regression
lr = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
p = lr.predict(X_va)
print("\nLogisticRegression(max_iter=1000), validation set, churn class")
print(f"  accuracy = {accuracy_score(y_va, p):.3f}  precision = {precision_score(y_va, p):.3f}  "
      f"recall = {recall_score(y_va, p):.3f}  F1 = {f1_score(y_va, p):.3f}")

# ---------------------------------------------------------------- 3. unrestricted tree and default forest
print("\nTraining accuracy next to validation F1 (the gap is overfitting)")
for name, model in [("DecisionTree (unrestricted)", DecisionTreeClassifier(random_state=42)),
                    ("RandomForest (default, 100 trees)", RandomForestClassifier(n_estimators=100, random_state=42))]:
    m = pipe(model).fit(X_tr, y_tr)
    print(f"  {name:<34} train accuracy = {accuracy_score(y_tr, m.predict(X_tr)):.3f}   "
          f"validation F1 = {f1_score(y_va, m.predict(X_va)):.3f}")

# ---------------------------------------------------------------- 4. sweep the tree's max_depth
rows = []
for depth in range(1, 11):
    m = pipe(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_tr, y_tr)
    rows.append({"max_depth": depth,
                 "train_accuracy": round(accuracy_score(y_tr, m.predict(X_tr)), 3),
                 "validation_F1": round(f1_score(y_va, m.predict(X_va)), 3)})
sweep = pd.DataFrame(rows)
sweep["gap"] = (sweep["train_accuracy"] - sweep["validation_F1"]).round(3)
print("\nDecision tree, max_depth sweep")
print(sweep.to_string(index=False))
best = sweep.loc[sweep["validation_F1"].idxmax()]
print(f"\nbest validation F1 at max_depth = {int(best['max_depth'])} ({best['validation_F1']:.3f})")
