"""Part A, task 2: audit the raw tables. Nothing is changed here, we only MEASURE the mess."""
import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")


def basic_audit(df, name):
    """Print shape, data types, and missing-value count and percentage for every column."""
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
    })
    print(summary)


basic_audit(subs, "subscribers.csv (raw)")
basic_audit(rech, "recharges.csv (raw)")

# ---------------- subscribers: the specific figures the brief asks for
print("\n--- subscribers: specific checks ---")
print("rows:", len(subs))
print("exact duplicate rows:", subs.duplicated().sum())
print("distinct subscriber_id:", subs["subscriber_id"].nunique())
print("blank age:", subs["age"].isna().sum())
print("age outside 10-100:", ((subs["age"] < 10) | (subs["age"] > 100)).sum())  # NaN compares False, so blanks are not counted
print("blank payment_mode:", subs["payment_mode"].isna().sum())
print("distinct raw city spellings:", subs["city"].nunique())
print("distinct raw auto_renew spellings:", subs["auto_renew"].nunique())
print("blank next_cycle_recharge_inr:", subs["next_cycle_recharge_inr"].isna().sum())

# ---------------- recharges
print("\n--- recharges: specific checks ---")
print("rows:", len(rech))
print("exact duplicate rows:", rech.duplicated().sum())
print("distinct recharge_id:", rech["recharge_id"].nunique())

# amount_inr is read as text (object) because some cells look like "INR 498".
# to_numeric(errors="coerce") turns anything that is not a plain number into NaN.
as_number = pd.to_numeric(rech["amount_inr"], errors="coerce")
print("amount_inr not a plain number:", as_number.isna().sum())
print("distinct raw status spellings:", rech["status"].nunique())
print("recharge rows with unknown subscriber_id:", (~rech["subscriber_id"].isin(subs["subscriber_id"])).sum())
