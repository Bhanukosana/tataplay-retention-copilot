"""Part B, task 2c: prove the damage done by leakage columns.
The same random forest is trained twice on the training rows and scored on the VALIDATION rows:
once with the two columns that are not known at prediction time, once without them."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from features import (CAT_COLS, FEATURES, LEAK_COLS, NUM_COLS, load_model_table,
                      make_preprocessor, make_splits)

df = load_model_table()
train, val, test = make_splits(df)          # the test set is not touched in this script


def run(num_cols, cat_cols, label):
    model = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    cols = num_cols + cat_cols
    model.fit(train[cols], train["churned"])
    pred = model.predict(val[cols])
    acc = accuracy_score(val["churned"], pred)
    f1 = f1_score(val["churned"], pred)          # churn class (label 1)
    print(f"{label:<34} validation accuracy = {acc:.3f}   churn-class F1 = {f1:.3f}")
    return acc, f1


print("Columns not known at prediction time:", LEAK_COLS)
print("  closure_request_logged  -> recorded while the subscriber is leaving, in the label window")
print("  next_cycle_recharge_inr -> known only after the next cycle completes (blank if they left)\n")

# next_cycle_recharge_inr is numeric (blanks left missing, the median imputer in the pipeline handles them)
# closure_request_logged is categorical
run(NUM_COLS + ["next_cycle_recharge_inr"], CAT_COLS + ["closure_request_logged"], "WITH the two leaky columns")
run(NUM_COLS, CAT_COLS, "WITHOUT them (honest features)")
