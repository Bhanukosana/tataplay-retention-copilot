"""Part B, tasks 1 and 2 (a)(b): class balance, modelling table, three-way split."""
from features import load_model_table, make_splits, NUM_COLS, CAT_COLS, FEATURES, LEAK_COLS

df = load_model_table()

# ---------------------------------------------------------------- task 1: class balance
n, churners = len(df), int(df["churned"].sum())
print(f"class balance: {churners} of {n} churned ({churners / n * 100:.2f}%)")

# ---------------------------------------------------------------- task 2a: modelling table
print("\nmodelling table shape:", df.shape)
print("numeric features    :", len(NUM_COLS))
print("categorical features:", len(CAT_COLS))
print("total features      :", len(FEATURES))
print("columns excluded because they are not known at prediction time:", LEAK_COLS)
print("\nrecharge features (first 5 rows):")
print(df[["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]].head().to_string(index=False))
print("\nmissing recency_days:", df["recency_days"].isna().sum())
print("subscribers with 0 successful recharges:", (df["n_success_6m"] == 0).sum())

# ---------------------------------------------------------------- task 2b: the split
train, val, test = make_splits(df)
print("\nsplit sizes and churners:")
for name, part in [("train", train), ("validation", val), ("test", test)]:
    print(f"  {name:<10} rows={len(part):>5}  churners={int(part['churned'].sum()):>4}  "
          f"churn rate={part['churned'].mean() * 100:.2f}%")
assert set(train["subscriber_id"]).isdisjoint(val["subscriber_id"])
assert set(train["subscriber_id"]).isdisjoint(test["subscriber_id"])
assert set(val["subscriber_id"]).isdisjoint(test["subscriber_id"])
print("no subscriber appears in more than one set: OK")
