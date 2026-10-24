
import requests
import pandas as pd
from bs4 import BeautifulSoup
from io import StringIO
from pathlib import Path
import time

BASE_URL = "https://www.footballdb.com/statistics/nfl/team-stats"

session = requests.Session()
session.headers.update({
    "User-Agent": "NFLPortfolioResearch/1.0"
})

COLUMN_NAMES = [
    "Team", "Games", "Total_Points", "PPG",
    "Rush_Yards", "Rush_YPG",
    "Pass_Yards", "Pass_YPG",
    "Total_Yards", "Total_YPG"
]


def scrape_stats(category, year):
    url = f"{BASE_URL}/{category}/{year}"
    response = session.get(url, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    tables = soup.find_all("table")

    if not tables:
        raise ValueError(f"No tables found: {url}")

    table = tables[0]

    # Read statistical values
    df = pd.read_html(StringIO(str(table)))[0]

    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Unexpected columns for {year}: {df.columns.tolist()}"
        )

    df.columns = COLUMN_NAMES

    # Extract clean team names from the HTML
    team_names = []

    for row in table.find_all("tr"):
        cells = row.find_all("td")

        if not cells:
            continue

        first_cell = cells[0]
        link = first_cell.find("a")

        if link:
            team = link.get_text(" ", strip=True)
        else:
            team = first_cell.get_text(" ", strip=True)

        team_names.append(team)

    if len(team_names) != len(df):
        raise ValueError(
            f"Team count mismatch: {year} {category}"
        )

    df["Team"] = team_names

    # Prefix columns to distinguish offense and defense
    prefix = "Off" if category == "offense-totals" else "Def"

    df = df.rename(columns={
        col: f"{prefix}_{col}"
        for col in df.columns
        if col not in ["Team", "Games"]
    })

    df["Season"] = year

    return df


def scrape_season(year):
    print(f"\nScraping {year}...")

    offense = scrape_stats("offense-totals", year)
    time.sleep(2)

    defense = scrape_stats("defense-totals", year)

    # Merge offense and defense by team
    merged = pd.merge(
        offense,
        defense,
        on=["Team", "Games", "Season"],
        how="inner",
        validate="one_to_one"
    )

    print(f"{year}: {len(merged)} teams collected")

    return merged



def main():
    Path("data").mkdir(exist_ok=True)

    all_seasons = []
    failed_seasons = []

    # Historical seasons for model training
    for year in range(2000, 2026):
        try:
            df = scrape_season(year)

            # Verify all teams were collected
            if len(df) != 32:
                raise ValueError(
                    f"Expected 32 teams, found {len(df)}"
                )

            if df["Team"].duplicated().any():
                raise ValueError("Duplicate team names found")

            if df.isna().any().any():
                raise ValueError("Missing values detected")

            all_seasons.append(df)

            print(f"Successfully collected {year}")

            # Be respectful of the website
            time.sleep(3)

        except Exception as e:
            print(f"ERROR collecting {year}: {e}")
            failed_seasons.append(year)

    if not all_seasons:
        print("No seasons collected.")
        return

    # Combine all historical seasons
    historical_df = pd.concat(
        all_seasons,
        ignore_index=True
    )

    # Organize by season and team
    historical_df = historical_df.sort_values(
        ["Season", "Team"]
    ).reset_index(drop=True)

    # Save historical dataset
    historical_df.to_csv(
        "data/nfl_historical_stats.csv",
        index=False
    )

    print("\n" + "=" * 50)
    print("HISTORICAL DATA COLLECTION COMPLETE")
    print("=" * 50)

    print("Total rows:", len(historical_df))
    print("Total columns:", len(historical_df.columns))
    print("Seasons collected:",
          historical_df["Season"].nunique())

    print("Failed seasons:", failed_seasons)

    print("\nPreview:")
    print(historical_df.head())

    print("\nSaved: data/nfl_historical_stats.csv")


if __name__ == "__main__":
    main()
