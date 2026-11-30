"""Part C, task 2: profile, name and assign the segments (K = 4), and write outputs/segments.csv.
The churn label is used ONLY to describe the segments, never to build them."""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

K = 4                                            # the K chosen in task 1
COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
os.makedirs("outputs", exist_ok=True)

subs = pd.read_csv("data/clean/subscribers.csv")
scaler = StandardScaler().fit(subs[COLS])
X = scaler.transform(subs[COLS])
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
subs["segment_id"] = km.labels_

# ---------------------------------------------------------------- 1. profile each segment
profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure_months=("tenure_months", "mean"),
    mean_hours_per_week=("hours_watched_per_week", "mean"),
    mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)

# ---------------------------------------------------------------- 2. name the segments by RULE, so the cluster numbers do not matter
premium = profile["mean_monthly_recharge_inr"].idxmax()          # highest mean monthly recharge
at_risk = profile["churn_rate"].idxmax()                         # highest churn rate
others = [s for s in profile.index if s not in (premium, at_risk)]
engaged = max(others, key=lambda s: profile.loc[s, "mean_hours_per_week"])
low_use = [s for s in others if s != engaged][0]
names = {premium: "Premium", at_risk: "At-Risk", engaged: "Engaged Regulars", low_use: "Low-Usage Budget"}
actions = {
    "Premium": "Protect with loyalty perks and early-renewal benefits; do not discount.",
    "At-Risk": "Proactive retention offer and a welcome call in the first months of tenure.",
    "Engaged Regulars": "Upsell HD and sports add-ons; keep them happy with content alerts.",
    "Low-Usage Budget": "Engagement nudges and a plan-fit review before they drift away.",
}
profile["segment_name"] = profile.index.map(names)
profile["recommended_action"] = profile["segment_name"].map(actions)
subs["segment_name"] = subs["segment_id"].map(names)

pd.set_option("display.width", 200)
print("Segment profile (cluster numbers are only labels, they have no order)\n")
print(profile.drop(columns="recommended_action").round(2).sort_values("mean_monthly_recharge_inr").to_string())
print("\nRecommended actions")
for seg in profile.sort_values("mean_monthly_recharge_inr").index:
    print(f"  {names[seg]:<18} {actions[names[seg]]}")

# ---------------------------------------------------------------- 3. assign a new subscriber BY HAND
new = np.array([4, 15, 520], dtype=float)                        # tenure 4 months, 15 h/week, INR 520
scaled = (new - scaler.mean_) / scaler.scale_                    # step 1: scale it with the fitted scaler
dist = np.sqrt(((km.cluster_centers_ - scaled) ** 2).sum(axis=1))  # step 2: Euclidean distance to every centroid
nearest = int(np.argmin(dist))                                   # step 3: the nearest centroid wins
print("\nNew subscriber: tenure 4 months, 15 hours/week, monthly recharge INR 520")
print("scaled values (tenure, hours, recharge):", scaled.round(3))
for seg in np.argsort(dist):
    print(f"  distance to {names[seg]:<18} (cluster {seg}): {dist[seg]:.3f}")
print(f"nearest centroid by hand: {names[nearest]} (cluster {nearest})")
sk = int(km.predict(scaled.reshape(1, -1))[0])
print(f"kmeans.predict says       : {names[sk]} (cluster {sk})  ->  agrees: {sk == nearest}")
assert sk == nearest

# ---------------------------------------------------------------- 4. write outputs/segments.csv
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("\nwrote outputs/segments.csv:", subs.shape[0], "rows")
