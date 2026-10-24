
import pandas as pd
from pathlib import Path

TEAM_MAPPING = {
    "Arizona Cardinals": "ARI",
    "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN",
    "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN",
    "Detroit Lions": "DET",
    "Green Bay Packers": "GB",
    "Houston Texans": "HOU",
    "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV",
    "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA",
    "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN",
    "New England Patriots": "NE",
    "New Orleans Saints": "NO",
    "New York Giants": "NYG",
    "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",

    # Historical franchise names
    "Oakland Raiders": "LV",
    "San Diego Chargers": "LAC",
    "St. Louis Rams": "LA",
    "Washington Redskins": "WAS",
    "Washington Football Team": "WAS"
}

def main():
    Path("data").mkdir(exist_ok=True)

    teams = pd.read_csv("data/nfl_historical_stats.csv")
    games = pd.read_csv("data/nfl_game_results.csv")

    
    
    # Standardize historical team abbreviations
    TEAM_ABBR_FIXES = {
        "OAK": "LV",
        "SD": "LAC",
        "STL": "LA"
    }

    # Normalize both home and away teams
    games["home_team"] = (
        games["home_team"]
        .str.strip()
        .replace(TEAM_ABBR_FIXES)
    )

    games["away_team"] = (
        games["away_team"]
        .str.strip()
        .replace(TEAM_ABBR_FIXES)
    )

    # Verify the replacements worked
    print("\nHistorical abbreviations remaining:")

    for column in ["home_team", "away_team"]:
        remaining = games[
            games[column].isin(["OAK", "SD", "STL"])
        ]

        print(f"{column}: {len(remaining)}")



    teams["team_abbr"] = teams["Team"].map(TEAM_MAPPING)

    # Check unmatched team names
    unmatched = teams.loc[
        teams["team_abbr"].isna(), "Team"
    ].unique()

    if len(unmatched) > 0:
        raise ValueError(
            f"Unmatched teams: {unmatched.tolist()}"
        )

    
    # Calculate regular-season win percentage
    regular_season = games[
        games["game_type"] == "REG"
    ].copy()

    # Each game contributes one record for each team
    home_records = regular_season[[
        "season", "home_team",
        "home_score", "away_score"
    ]].copy()

    home_records.columns = [
        "season", "team_abbr",
        "points_for", "points_against"
    ]

    away_records = regular_season[[
        "season", "away_team",
        "away_score", "home_score"
    ]].copy()

    away_records.columns = home_records.columns

    records = pd.concat(
        [home_records, away_records],
        ignore_index=True
    )

    records["win_value"] = (
        (records["points_for"] > records["points_against"]).astype(float)
        + 0.5 * (records["points_for"] == records["points_against"])
    )

    win_pct = (
        records.groupby(["season", "team_abbr"])
        .agg(
            wins=("win_value", "sum"),
            games_played=("win_value", "size")
        )
        .reset_index()
    )

    win_pct["Win_Pct"] = (
        win_pct["wins"] / win_pct["games_played"]
    )

    
    # Strength of schedule: average opponent win percentage
    home_opponents = regular_season[
        ["season", "home_team", "away_team"]
    ].rename(columns={
        "home_team": "team_abbr",
        "away_team": "opponent"
    })

    away_opponents = regular_season[
        ["season", "away_team", "home_team"]
    ].rename(columns={
        "away_team": "team_abbr",
        "home_team": "opponent"
    })

    opponents = pd.concat(
        [home_opponents, away_opponents],
        ignore_index=True
    )

    opponent_records = win_pct[
        ["season", "team_abbr", "Win_Pct"]
    ].rename(columns={
        "team_abbr": "opponent",
        "Win_Pct": "Opponent_Win_Pct"
    })

    opponents = opponents.merge(
        opponent_records,
        on=["season", "opponent"],
        how="left",
        validate="many_to_one"
    )

    if opponents["Opponent_Win_Pct"].isna().any():
        raise ValueError("Missing opponent win percentages")

    sos = (
        opponents.groupby(["season", "team_abbr"])
        ["Opponent_Win_Pct"]
        .mean()
        .reset_index(name="Strength_of_Schedule")
    )

    win_pct = win_pct.merge(
        sos,
        on=["season", "team_abbr"],
        how="left",
        validate="one_to_one"
    )

    # Add win percentage to our team statistics
    teams = teams.merge(
        win_pct[["season", "team_abbr", "Win_Pct", "Strength_of_Schedule"]],
        left_on=["Season", "team_abbr"],
        right_on=["season", "team_abbr"],
        how="left",
        validate="one_to_one"
    )

    if teams["Win_Pct"].isna().any():
        raise ValueError("Missing regular-season win percentages")


    # Playoff games only
    playoffs = games[
        games["game_type"].isin(
            ["WC", "DIV", "CON", "SB"]
        )
    ].copy()

    # Remove tied games
    playoffs = playoffs[
        playoffs["is_tie"] == 0
    ]

    features = [
    "Off_PPG",
    "Off_Rush_YPG",
    "Off_Pass_YPG",
    "Off_Total_YPG",
    "Def_PPG",
    "Def_Rush_YPG",
    "Def_Pass_YPG",
    "Def_Total_YPG",
    "Win_Pct",
    "Strength_of_Schedule"
    ]

    # Attach home team statistics
    home_stats = teams[
        ["Season", "team_abbr"] + features
    ].copy()

    home_stats = home_stats.rename(
        columns={
            "Season": "season",
            "team_abbr": "home_team",
            **{f: f"home_{f}" for f in features}
        }
    )

    playoffs = playoffs.merge(
        home_stats,
        on=["season", "home_team"],
        how="left",
        validate="many_to_one"
    )

    # Attach away team statistics
    away_stats = teams[
        ["Season", "team_abbr"] + features
    ].copy()

    away_stats = away_stats.rename(
        columns={
            "Season": "season",
            "team_abbr": "away_team",
            **{f: f"away_{f}" for f in features}
        }
    )

    playoffs = playoffs.merge(
        away_stats,
        on=["season", "away_team"],
        how="left",
        validate="many_to_one"
    )

    # Validate missing values before training
    missing = playoffs[
        [f"home_{f}" for f in features] +
        [f"away_{f}" for f in features]
    ].isna().sum()

    
    if missing.any():
        print("\nMissing feature values:")
        print(missing[missing > 0])

        # Identify unmatched home teams
        missing_home = playoffs[
            playoffs["home_Off_PPG"].isna()
        ][["season", "game_type", "home_team", "away_team"]]

        # Identify unmatched away teams
        missing_away = playoffs[
            playoffs["away_Off_PPG"].isna()
        ][["season", "game_type", "home_team", "away_team"]]

        print("\nUNMATCHED HOME TEAMS:")
        print(missing_home.to_string(index=False))

        print("\nUNMATCHED AWAY TEAMS:")
        print(missing_away.to_string(index=False))

        print("\nTeam abbreviations in FootballDB:")
        print(sorted(teams["team_abbr"].unique()))

        print("\nTeam abbreviations in playoff games:")
        print(sorted(
            set(playoffs["home_team"]) |
            set(playoffs["away_team"])
        ))

        raise ValueError(
            "Some playoff games could not be matched."
        )


    # Create matchup difference features
    
    # Create matchup difference features
    for feature in features:
        playoffs[f"diff_{feature}"] = (
            playoffs[f"home_{feature}"] -
            playoffs[f"away_{feature}"]
        )

    # Calculate net points scored per game
    playoffs["home_point_diff"] = (
        playoffs["home_Off_PPG"] -
        playoffs["home_Def_PPG"]
    )

    playoffs["away_point_diff"] = (
        playoffs["away_Off_PPG"] -
        playoffs["away_Def_PPG"]
    )

    # Compare each team's point differential
    playoffs["diff_Point_Differential"] = (
        playoffs["home_point_diff"] -
        playoffs["away_point_diff"]
    )

    # Select columns for the training dataset
    output = [
        "season",
        "week",
        "game_type",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_win"
    ] + [f"diff_{f}" for f in features] + [
        "diff_Point_Differential"
    ]



    training_df = playoffs[output]

    training_df.to_csv(
        "data/nfl_training_data.csv",
        index=False
    )

    print("Training dataset created!")
    print("Shape:", training_df.shape)
    print("\nGames by season:")
    print(training_df.groupby("season").size())
    print("\nPreview:")
    print(training_df.head())

    

if __name__ == "__main__":
    main()
