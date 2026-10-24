
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "nfl_2026_stats.csv"
)

games = df["Games"].sum() / 2

off_rush = (
    df["Off_Rush_YPG"] * df["Games"]
).sum()

def_rush = (
    df["Def_Rush_YPG"] * df["Games"]
).sum()

off_pass = (
    df["Off_Pass_YPG"] * df["Games"]
).sum()

def_pass = (
    df["Def_Pass_YPG"] * df["Games"]
).sum()

print("\n2026 DATA VALIDATION")
print("-" * 50)

print("Games represented:", games)

print("\nRUSHING YARDS")
print("Offensive total:", round(off_rush))
print("Defensive total:", round(def_rush))
print("Difference:", round(off_rush - def_rush))

print("\nPASSING YARDS")
print("Offensive total:", round(off_pass))
print("Defensive total:", round(def_pass))
print("Difference:", round(off_pass - def_pass))

print("\nPOINTS")
points_for = (
    df["Off_PPG"] * df["Games"]
).sum()

points_against = (
    df["Def_PPG"] * df["Games"]
).sum()

print("Points scored:", round(points_for))
print("Points allowed:", round(points_against))
print(
    "Difference:",
    round(points_for - points_against)
)

print("\nVALIDATION COMPLETE")
