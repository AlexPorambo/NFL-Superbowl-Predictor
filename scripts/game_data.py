
import pandas as pd
from pathlib import Path

URL = (
    "https://github.com/nflverse/nfldata/"
    "raw/refs/heads/master/data/games.csv"
)

def main():
    Path("data").mkdir(exist_ok=True)

    print("Downloading NFL game results...")

    df = pd.read_csv(URL)

    print("Available columns:")
    print(df.columns.tolist())

    # Filter historical seasons
    df = df[
        (df["season"] >= 2002) &
        (df["season"] <= 2025)
    ].copy()

    # Keep completed games
    df = df.dropna(
        subset=["home_score", "away_score"]
    )

    # Create prediction target
    df["home_win"] = (
        df["home_score"] > df["away_score"]
    ).astype(int)

    # Mark tied games separately
    df["is_tie"] = (
        df["home_score"] == df["away_score"]
    ).astype(int)

    # Keep relevant columns
    columns = [
        "season",
        "week",
        "game_type",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_win",
        "is_tie"
    ]

    df = df[columns]

    df.to_csv(
        "data/nfl_game_results.csv",
        index=False
    )

    print("\nDataset shape:", df.shape)
    print(df.head())

    print("\nSaved to data/nfl_game_results.csv")


if __name__ == "__main__":
    main()
