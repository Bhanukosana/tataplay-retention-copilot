"""Part C, task 1: cluster subscribers with K-means (unsupervised: the churn label is NOT used)."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

subs = pd.read_csv("data/clean/subscribers.csv")
CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

# K-means works with distances, so the three columns must be on the same scale.
X = StandardScaler().fit_transform(subs[CLUSTER_COLS])
print("subscribers clustered:", X.shape[0], "| columns used:", CLUSTER_COLS)

rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rows.append({"K": k,
                 "inertia": round(km.inertia_, 1),
                 "silhouette": round(silhouette_score(X, km.labels_), 3)})
table = pd.DataFrame(rows)
# how much the inertia fell compared with the previous K (a big drop = a real structure, a small drop = diminishing returns)
table["drop_vs_previous_K_%"] = (-table["inertia"].pct_change() * 100).round(1)
print()
print(table.to_string(index=False))
