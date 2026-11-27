"""Part A, tasks 3 and 4: clean subscribers and recharges.
Every rule prints how many rows or values it changed, so the README can document it.
Missing values are NOT filled here (imputation belongs inside the Part B pipeline, after the split)."""
import os
import numpy as np
import pandas as pd

os.makedirs("data/clean", exist_ok=True)
subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# =====================================================================  SUBSCRIBERS
print("===== cleaning subscribers =====")

# Rule 1: remove exact duplicate rows
before = len(subs)
subs = subs.drop_duplicates()
print(f"Rule 1  duplicates removed: {before - len(subs)}  ->  {len(subs)} rows")

# Rule 2: standardise city. Trim spaces, ignore case, then map the alternative names.
CITY_MAP = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}
old_city = subs["city"].copy()
subs["city"] = subs["city"].str.strip().str.lower().map(CITY_MAP)
assert subs["city"].notna().all(), "a city spelling is missing from CITY_MAP"
print(f"Rule 2  city values changed: {(old_city != subs['city']).sum()}  "
      f"({old_city.nunique()} raw spellings -> {subs['city'].nunique()} cities)")

# Rule 3: auto_renew to exactly Yes / No
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
old_auto = subs["auto_renew"].copy()
subs["auto_renew"] = subs["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
assert subs["auto_renew"].notna().all()
print(f"Rule 3  auto_renew values changed: {(old_auto != subs['auto_renew']).sum()}")

# Rule 4: impossible ages (outside 10-100) become missing. We do NOT fill them.
bad_age = (subs["age"] < 10) | (subs["age"] > 100)
subs.loc[bad_age, "age"] = np.nan
print(f"Rule 4  impossible ages set to missing: {bad_age.sum()}")

print("\ncity counts:\n", subs["city"].value_counts().to_string())
print("\nauto_renew counts:\n", subs["auto_renew"].value_counts().to_string())
print("\nmissing age:", subs["age"].isna().sum(), "| missing payment_mode:", subs["payment_mode"].isna().sum())
print(f"churned: {subs['churned'].sum()} of {len(subs)} ({subs['churned'].mean() * 100:.2f}%)")

# =====================================================================  RECHARGES
print("\n===== cleaning recharges =====")

# Rule 1: remove exact duplicate rows
before = len(rech)
rech = rech.drop_duplicates()
print(f"Rule 1  duplicates removed: {before - len(rech)}  ->  {len(rech)} rows")

# Rule 2: remove rows whose subscriber does not exist in the (clean) subscribers table
before = len(rech)
rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
print(f"Rule 2  orphan rows removed: {before - len(rech)}  ->  {len(rech)} rows")

# Rule 3: lower-case status
old_status = rech["status"].copy()
rech["status"] = rech["status"].str.strip().str.lower()
print(f"Rule 3  status values changed: {(old_status != rech['status']).sum()}")

# Rule 4: amount_inr to numbers. Text like "INR 498" cannot be converted, so we rebuild it
# as that subscriber's monthly_recharge_inr.
amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
unconvertible = amount.isna()
fallback = rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
rech["amount_inr"] = amount.fillna(fallback)
print(f"Rule 4  amounts rebuilt from monthly_recharge_inr: {unconvertible.sum()}")

# Rule 5: parse recharge_date as a real date
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
print("Rule 5  recharge_date parsed as", rech["recharge_date"].dtype)

print("\nstatus counts:\n", rech["status"].value_counts().to_string())
total = rech.loc[rech["status"] == "success", "amount_inr"].sum()
print(f"\ntotal successful recharge amount: INR {total:,.0f}")

# =====================================================================  SAVE
subs.to_csv("data/clean/subscribers.csv", index=False)
rech.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)   # plans is copied unchanged
print("\nsaved data/clean/subscribers.csv, recharges.csv, plans.csv")
