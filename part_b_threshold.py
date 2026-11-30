"""Part B, task 6: choose the alert threshold by cost on VALIDATION, then evaluate ONCE on the test set.
Cost of a threshold = 1,200 x (missed churners) + 300 x (needless offers)."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from features import FEATURES, load_model_table, make_splits

COST_MISS = 1200      # a churner we did not flag: lost revenue
COST_OFFER = 300      # a retention offer given to someone who would have stayed

df = load_model_table()
train, val, test = make_splits(df)
models = joblib.load("outputs/tuned_models.joblib")
names = {"logistic_regression": "Logistic regression", "random_forest": "Random forest"}
thresholds = np.round(np.arange(0.10, 0.9001, 0.05), 2)        # 0.10, 0.15, ... 0.90


def cost_of(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COST_MISS * fn + COST_OFFER * fp


# ---------------------------------------------------------------- 1. choose each model's threshold on VALIDATION
chosen = {}
curves = {}
for key, model in models.items():
    proba = model.predict_proba(val[FEATURES])[:, 1]
    costs = [cost_of(val["churned"], (proba >= t).astype(int)) for t in thresholds]
    curves[key] = costs
    best = int(np.argmin(costs))                                # first (lowest) threshold wins a tie
    chosen[key] = {"threshold": float(thresholds[best]), "validation_cost": int(costs[best])}

print("Validation cost curve (INR) for every threshold")
curve_table = pd.DataFrame({"threshold": thresholds,
                            "Logistic regression": curves["logistic_regression"],
                            "Random forest": curves["random_forest"]})
print(curve_table.to_string(index=False))
print()
for key, c in chosen.items():
    print(f"{names[key]:<20} cheapest validation threshold = {c['threshold']:.2f}   validation cost = INR {c['validation_cost']:,}")

# ---------------------------------------------------------------- 2. select ONE model using VALIDATION cost only
selected = min(chosen, key=lambda k: chosen[k]["validation_cost"])
print(f"\nSelected model (lowest validation cost): {names[selected]}")

# ---------------------------------------------------------------- 3. only now: apply each model once to the TEST set
y_test = test["churned"]
no_action = COST_MISS * int(y_test.sum())
offer_all = COST_OFFER * int((y_test == 0).sum())
print(f"\nTEST set ({len(test)} subscribers, {int(y_test.sum())} churners)")
print(f"  reference policy 'no action'      : INR {no_action:,}")
print(f"  reference policy 'offer everybody': INR {offer_all:,}")

rows = []
for key, model in models.items():
    t = chosen[key]["threshold"]
    pred = (model.predict_proba(test[FEATURES])[:, 1] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    rows.append({"model": names[key], "threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                 "precision": round(precision_score(y_test, pred), 3),
                 "recall": round(recall_score(y_test, pred), 3),
                 "F1": round(f1_score(y_test, pred), 3),
                 "cost_INR": int(COST_MISS * fn + COST_OFFER * fp),
                 "pct_of_no_action": round((COST_MISS * fn + COST_OFFER * fp) / no_action * 100, 1)})
result = pd.DataFrame(rows)
print(result.to_string(index=False))

# ---------------------------------------------------------------- 4. the three test-set bars for the SELECTED model
sel = result[result["model"] == names[selected]].iloc[0]
print(f"\nBars for the selected model ({names[selected]}):")
print(f"  cost <= 60% of no-action (INR {0.6 * no_action:,.0f}) : {sel['cost_INR']:,}  -> {'PASS' if sel['cost_INR'] <= 0.6 * no_action else 'FAIL'}")
print(f"  recall >= 0.55                         : {sel['recall']:.3f}  -> {'PASS' if sel['recall'] >= 0.55 else 'FAIL'}")
print(f"  F1 >= 0.50                             : {sel['F1']:.3f}  -> {'PASS' if sel['F1'] >= 0.50 else 'FAIL'}")

# ---------------------------------------------------------------- 5. remember the choice for task 7
with open("outputs/threshold_choice.json", "w") as f:
    json.dump({"selected": selected, "chosen": chosen}, f, indent=2)
print("\nsaved outputs/threshold_choice.json")
