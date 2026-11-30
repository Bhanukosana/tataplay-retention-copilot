"""Part C, task 4: revenue at risk = churn probability x predicted next-cycle recharge.
Inputs: outputs/test_scores.csv (Part B), outputs/spend_model_ridge.joblib (task 3), outputs/segments.csv (task 2)."""
import joblib
import pandas as pd

FEATS = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]

scores = pd.read_csv("outputs/test_scores.csv")            # the 480 test subscribers: subscriber_id, churn_probability, churned
subs = pd.read_csv("data/clean/subscribers.csv")
segments = pd.read_csv("outputs/segments.csv")
ridge = joblib.load("outputs/spend_model_ridge.joblib")

df = (scores.merge(subs[["subscriber_id"] + FEATS], on="subscriber_id", how="left")
            .merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left"))
assert len(df) == 480 and df[FEATS].notna().all().all()

# predicted next-cycle recharge for EVERY test subscriber, including those who left
df["predicted_next_recharge_inr"] = ridge.predict(df[FEATS])
df["revenue_at_risk_inr"] = df["churn_probability"] * df["predicted_next_recharge_inr"]

top15 = (df.sort_values("revenue_at_risk_inr", ascending=False)
           .head(15)[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
                      "revenue_at_risk_inr", "segment_name", "churned"]]
           .reset_index(drop=True))
top15.to_csv("outputs/retention_priority.csv", index=False)

pd.set_option("display.width", 200)
print(top15.round({"churn_probability": 3, "predicted_next_recharge_inr": 1, "revenue_at_risk_inr": 1}).to_string())
print(f"\nrows written to outputs/retention_priority.csv: {len(top15)}")
print(f"sum of revenue at risk of these 15 subscribers : INR {top15['revenue_at_risk_inr'].sum():,.0f}")
print(f"how many of the 15 actually churned             : {int(top15['churned'].sum())} of 15  (base rate in the test set: 21.5%)")
print("segments of the 15:", top15["segment_name"].value_counts().to_dict())
