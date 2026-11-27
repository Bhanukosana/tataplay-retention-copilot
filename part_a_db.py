"""Part A, task 5: store the clean tables in SQLite and run the four queries in sql/queries.sql."""
import re
import sqlite3
import pandas as pd

# ---------------------------------------------------------------- 1. build the database
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")     # recharge_date stays as 'YYYY-MM-DD' text, which sorts correctly
plans = pd.read_csv("data/clean/plans.csv")

con = sqlite3.connect("data/tataplay.db")
subs.to_sql("subscribers", con, if_exists="replace", index=False)
rech.to_sql("recharges", con, if_exists="replace", index=False)
plans.to_sql("plans", con, if_exists="replace", index=False)
print("tables in database:", [r[0] .venvfor r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")])

# ---------------------------------------------------------------- 2. read the queries file
sql_text = open("sql/queries.sql").read()
parts = re.split(r"^-- (Q\d) .*$", sql_text, flags=re.M)      # ['header', 'Q1', body1, 'Q2', body2, ...]
queries = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run(name):
    """Run one named query from the SQL file and return the result as a DataFrame."""
    return pd.read_sql_query(queries[name], con)


# ---------------------------------------------------------------- Q1
q1 = run("Q1")
print("\n===== Q1 revenue by plan =====")
print(q1.to_string(index=False))
# confirm one row with pandas
ok = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id") \
         .merge(plans[["plan_id", "plan_name"]], on="plan_id")
check = ok.groupby("plan_name")["amount_inr"].agg(["sum", "mean"])
print("pandas check for Premium:", round(check.loc["Premium", "sum"]), round(check.loc["Premium", "mean"], 2))

# ---------------------------------------------------------------- Q2
q2 = run("Q2")
print("\n===== Q2 subscribers who never successfully recharged =====")
print("subscribers:", len(q2), "| of whom tenure_months = 0:", (q2["tenure_months"] == 0).sum())

# ---------------------------------------------------------------- Q3
q3 = run("Q3")
print("\n===== Q3 ranking within a city =====")
print("subscribers with RANK() = 1, per city:")
print(q3[q3["rnk"] == 1].groupby("city").size().to_string())
print("subscribers with ROW_NUMBER() = 1, per city:")
print(q3[q3["row_num"] == 1].groupby("city").size().to_string())
print("\nKolkata, first four rows:")
print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

# ---------------------------------------------------------------- Q4
q4 = run("Q4")
print("\n===== Q4 running total for TP00010 =====")
print(q4.to_string(index=False))

con.close()
