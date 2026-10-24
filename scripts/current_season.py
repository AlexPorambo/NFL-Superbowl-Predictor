from pathlib import Path
from datetime import date
import nflreadpy as nfl
import pandas as pd


def current_nfl_season():
    today = date.today()
    return today.year if today.month >= 3 else today.year - 1
SEASON = current_nfl_season()

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / f"nfl_{SEASON}_stats.csv"

print(f"Loading {SEASON} NFL statistics...")

# ---------------------------------------
# LOAD DATA
# ---------------------------------------

stats = nfl.load_team_stats(
    seasons=[SEASON],
    summary_level="reg"
).to_pandas()

games = nfl.load_schedules(
    seasons=[SEASON]
).to_pandas()

pbp = nfl.load_pbp(
    seasons=[SEASON]
).to_pandas()

games = games[
    (games["game_type"] == "REG")
    & games["home_score"].notna()
    & games["away_score"].notna()
].copy()

stats = stats[
    (stats["season_type"] == "REG")
    & (stats["games"] > 0)
].copy()

pbp = pbp[
    (pbp["season_type"] == "REG")
    & pbp["game_id"].isin(games["game_id"])
].copy()

print("Completed regular-season games:", len(games))
print("Play-by-play rows:", len(pbp))

# ---------------------------------------
# OFFENSIVE STATISTICS
# ---------------------------------------

stats["Off_Rush_YPG"] = (
    stats["rushing_yards"] / stats["games"]
)

stats["Off_Pass_YPG"] = (
    stats["passing_yards"] / stats["games"]
)

stats["Off_Total_YPG"] = (
    stats["Off_Rush_YPG"] + stats["Off_Pass_YPG"]
)

# ---------------------------------------
# POINTS SCORED / ALLOWED
# ---------------------------------------

home = games[
    ["home_team", "home_score", "away_score"]
].copy()

home.columns = [
    "Team", "Points_For", "Points_Against"
]

away = games[
    ["away_team", "away_score", "home_score"]
].copy()

away.columns = [
    "Team", "Points_For", "Points_Against"
]

scores = pd.concat(
    [home, away],
    ignore_index=True
)

points = scores.groupby("Team").agg(
    Games_Scored=("Points_For", "size"),
    Total_Points_For=("Points_For", "sum"),
    Total_Points_Against=("Points_Against", "sum")
).reset_index()

points["Off_PPG"] = (
    points["Total_Points_For"]
    / points["Games_Scored"]
)

points["Def_PPG"] = (
    points["Total_Points_Against"]
    / points["Games_Scored"]
)

# ---------------------------------------
# DEFENSIVE YARDAGE
# ---------------------------------------

# Use official play-level yardage fields:
# rushing yards from rushing plays
# passing yards from completed passes

pbp["Rush_Yards"] = pbp["rushing_yards"].fillna(0)
pbp["Pass_Yards"] = pbp["passing_yards"].fillna(0)

# Aggregate yards gained against each defense
defense = pbp.groupby("defteam").agg(
    Rush_Allowed=("Rush_Yards", "sum"),
    Pass_Allowed=("Pass_Yards", "sum")
).reset_index()

defense = defense.rename(
    columns={"defteam": "Team"}
)

defense = defense.merge(
    points[["Team", "Games_Scored"]],
    on="Team",
    how="left"
)

defense["Def_Rush_YPG"] = (
    defense["Rush_Allowed"]
    / defense["Games_Scored"]
)

defense["Def_Pass_YPG"] = (
    defense["Pass_Allowed"]
    / defense["Games_Scored"]
)

defense["Def_Total_YPG"] = (
    defense["Def_Rush_YPG"]
    + defense["Def_Pass_YPG"]
)

# ---------------------------------------
# FINAL DATASET
# ---------------------------------------

result = stats[
    [
        "team",
        "games",
        "Off_Rush_YPG",
        "Off_Pass_YPG",
        "Off_Total_YPG"
    ]
].rename(
    columns={
        "team": "Team",
        "games": "Games"
    }
)

result = result.merge(
    points[
        ["Team", "Off_PPG", "Def_PPG"]
    ],
    on="Team",
    how="left"
)

result = result.merge(
    defense[
        [
            "Team",
            "Def_Rush_YPG",
            "Def_Pass_YPG",
            "Def_Total_YPG"
        ]
    ],
    on="Team",
    how="left"
)

columns = [
    "Team",
    "Games",
    "Off_PPG",
    "Off_Rush_YPG",
    "Off_Pass_YPG",
    "Off_Total_YPG",
    "Def_PPG",
    "Def_Rush_YPG",
    "Def_Pass_YPG",
    "Def_Total_YPG"
]

result = result[columns]

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT,
    index=False
)

print("\n2026 STATISTICS")
print("-" * 80)
print(result.round(2).to_string(index=False))

print("\nTeams:", len(result))
print("Missing values:", result.isna().sum().sum())
print("\nSaved to:", OUTPUT)
