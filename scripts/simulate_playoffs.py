import pandas as pd
import numpy as np
from functools import lru_cache
from sklearn.ensemble import RandomForestClassifier

SEASON = 2025
SIMULATIONS = 10000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# Load historical data
training = pd.read_csv("data/nfl_training_data.csv")
teams = pd.read_csv("data/nfl_historical_stats.csv")
games = pd.read_csv("data/nfl_game_results.csv")

# Normalize historical franchise abbreviations
ABBR_FIXES = {
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LA"
}

games["home_team"] = games["home_team"].replace(ABBR_FIXES)
games["away_team"] = games["away_team"].replace(ABBR_FIXES)

# Use original eight features
FEATURES = [
    "Off_PPG",
    "Off_Rush_YPG",
    "Off_Pass_YPG",
    "Off_Total_YPG",
    "Def_PPG",
    "Def_Rush_YPG",
    "Def_Pass_YPG",
    "Def_Total_YPG"
]

DIFF_FEATURES = [f"diff_{f}" for f in FEATURES]

# Train without seeing the 2025 postseason
historical = training[training["season"] < SEASON]

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=4,
    min_samples_leaf=5,
    random_state=42
)

model.fit(
    historical[DIFF_FEATURES],
    historical["home_win"]
)

# Get the 2025 playoff field
playoff_games = games[
    (games["season"] == SEASON) &
    (games["game_type"].isin(["WC", "DIV", "CON", "SB"]))
].copy()

if len(playoff_games) != 13:
    raise ValueError(
        f"Expected 13 playoff games, found {len(playoff_games)}"
    )

# Use wildcard games to identify participating teams
wildcard = playoff_games[
    playoff_games["game_type"] == "WC"
]

# All teams appearing in postseason games
playoff_teams = set(playoff_games["home_team"]) | set(
    playoff_games["away_team"]
)

print("2025 playoff teams:", sorted(playoff_teams))

# Use the team mapping from prepare_data.py
from scripts.prepare_data import TEAM_MAPPING

season_teams = teams[teams["Season"] == SEASON].copy()
season_teams["team_abbr"] = season_teams["Team"].map(TEAM_MAPPING)

team_stats = season_teams.set_index("team_abbr")

missing = playoff_teams - set(team_stats.index)

if missing:
    raise ValueError(f"Missing team statistics: {missing}")

@lru_cache(maxsize=None)
def win_probability(home, away):
    """Predict the designated home team's win probability."""
    home_stats = team_stats.loc[home]
    away_stats = team_stats.loc[away]

    differences = [
        home_stats[feature] - away_stats[feature]
        for feature in FEATURES
    ]

    matchup = pd.DataFrame(
        [differences],
        columns=DIFF_FEATURES
    )

    return float(model.predict_proba(matchup)[0, 1])


# Inspect the first playoff matchups
print("\n2025 Wild Card Predictions")
print("-" * 50)

for _, game in wildcard.iterrows():
    home = game["home_team"]
    away = game["away_team"]

    probability = win_probability(home, away)

    print(
        f"{away} @ {home}: "
        f"{home} win probability = {probability:.1%}"
    )


# 2025 playoff seeds
PLAYOFF_SEEDS = {
    "AFC": {
        1: "DEN",
        2: "NE",
        3: "JAX",
        4: "PIT",
        5: "HOU",
        6: "BUF",
        7: "LAC"
    },
    "NFC": {
        1: "SEA",
        2: "CHI",
        3: "PHI",
        4: "CAR",
        5: "LA",
        6: "SF",
        7: "GB"
    }
}

expected_teams = {
    team
    for conference in PLAYOFF_SEEDS.values()
    for team in conference.values()
}

if expected_teams != playoff_teams:
    raise ValueError(
        "Playoff seeds do not match the postseason teams."
    )


def simulate_game(home, away, neutral=False):
    """Simulate one playoff game using model probabilities."""

    if neutral:
        # No true home team at a neutral site.
        # Average the two possible team orientations.
        p_home = win_probability(home, away)
        p_away = win_probability(away, home)

        probability = (p_home + (1 - p_away)) / 2
    else:
        probability = win_probability(home, away)

    return home if rng.random() < probability else away



def simulate_conference(seeds, advancement):
    """Simulate a conference and track round advancement."""

    seed_lookup = {
        team: seed
        for seed, team in seeds.items()
    }

    # Wild Card Round
    winners = [
        simulate_game(seeds[2], seeds[7]),
        simulate_game(seeds[3], seeds[6]),
        simulate_game(seeds[4], seeds[5])
    ]

    # No. 1 seed receives a bye
    remaining = [seeds[1]] + winners

    # Teams reaching the Divisional Round
    for team in remaining:
        advancement[team]["Divisional"] += 1

    # Reseed for Divisional Round
    remaining.sort(key=lambda team: seed_lookup[team])

    divisional_winners = [
        simulate_game(remaining[0], remaining[-1]),
        simulate_game(remaining[1], remaining[2])
    ]

    # Teams reaching the Conference Championship
    for team in divisional_winners:
        advancement[team]["Conference"] += 1

    divisional_winners.sort(
        key=lambda team: seed_lookup[team]
    )

    champion = simulate_game(
        divisional_winners[0],
        divisional_winners[1]
    )

    return champion




def simulate_super_bowl(advancement):
    """Simulate the postseason and track Super Bowl appearances."""

    afc_champion = simulate_conference(
        PLAYOFF_SEEDS["AFC"],
        advancement
    )

    nfc_champion = simulate_conference(
        PLAYOFF_SEEDS["NFC"],
        advancement
    )

    advancement[afc_champion]["Super_Bowl"] += 1
    advancement[nfc_champion]["Super_Bowl"] += 1

    champion = simulate_game(
        afc_champion,
        nfc_champion,
        neutral=True
    )

    advancement[champion]["Champion"] += 1

    return champion



# Track how far every team advances
advancement = {
    team: {
        "Divisional": 0,
        "Conference": 0,
        "Super_Bowl": 0,
        "Champion": 0
    }
    for team in playoff_teams
}

# Run simulations
for i in range(SIMULATIONS):
    simulate_super_bowl(advancement)

    if (i + 1) % 1000 == 0:
        print(
            f"Completed {i + 1:,} / "
            f"{SIMULATIONS:,} simulations"
        )

# Convert simulation counts into probabilities
results = pd.DataFrame([
    {
        "Team": team,
        "Divisional": counts["Divisional"] / SIMULATIONS,
        "Conference": counts["Conference"] / SIMULATIONS,
        "Super_Bowl": counts["Super_Bowl"] / SIMULATIONS,
        "Champion": counts["Champion"] / SIMULATIONS
    }
    for team, counts in advancement.items()
])

results = results.sort_values(
    "Champion",
    ascending=False
)

# Format display
display = results.copy()

for column in [
    "Divisional",
    "Conference",
    "Super_Bowl",
    "Champion"
]:
    display[column] = display[column].map(
        lambda value: f"{value:.2%}"
    )

print("\n2025 NFL PLAYOFF SIMULATION RESULTS")
print("-" * 85)
print(display.to_string(index=False))

# Validate simulation results
assert abs(results["Champion"].sum() - 1.0) < 1e-9
assert abs(results["Super_Bowl"].sum() - 2.0) < 1e-9
assert abs(results["Conference"].sum() - 4.0) < 1e-9
assert abs(results["Divisional"].sum() - 8.0) < 1e-9

# Save results
results.to_csv(
    "data/playoff_probabilities_2025.csv",
    index=False
)

print("\nAll probability checks passed!")
print("Saved to data/playoff_probabilities_2025.csv")
