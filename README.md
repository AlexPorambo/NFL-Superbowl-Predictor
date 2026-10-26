# Fourth Down Analytics

### NFL predictions, power rankings, and playoff simulations powered by machine learning

**Fourth Down Analytics** is an interactive NFL analytics application built with Python and Streamlit. It combines historical team performance, a machine-learning matchup model, and Monte Carlo simulation to explore team strength, possible playoff fields, and Super Bowl outcomes.

The project was developed as an independent computer science and data analytics portfolio project. It is **not affiliated with or endorsed by the NFL or its teams**.

> **Forecasting note:** In-season rankings and playoff odds are experimental scenario estimates, not calibrated betting probabilities or official NFL playoff projections.

## Features

| Feature | Description |
| --- | --- |
| **Season overview** | Top-rated teams and league-wide model strength comparisons. |
| **Matchup predictor** | Estimates a neutral-site win probability between any two teams using an eight-feature Random Forest model. |
| **Power rankings** | Ranks 32 teams by their average model-estimated win probability against the other 31 teams. |
| **Playoff forecast** | Simulates remaining regular-season games, assigns approximate playoff seeds, and runs a postseason bracket. |
| **Playoff chances** | Estimates each team's chance of reaching the playoffs and advancing through subsequent rounds. |
| **Potential matchups** | Reports the frequency of possible Wild Card matchups across simulated seasons. |
| **If the season ended today** | Shows a hypothetical playoff field based on current records and simplified tiebreakers, with a separate postseason simulation. |
| **Model performance** | Displays historical walk-forward accuracy, log loss, Brier score, and calibration information. |
| **Multi-season support** | Detects available season statistics files without requiring a new hardcoded page for each year. |

## Application preview

![Fourth Down Analytics overview](assets/preview1.png)
![Fourth Down Analytics overview](assets/preview2.png)


## Tech stack

- **Python** — data processing, model training, and simulation
- **pandas / NumPy** — tabular data preparation and numerical operations
- **scikit-learn** — Random Forest classification
- **Streamlit** — interactive web application
- **Plotly** — charts and probability visualizations
- **nflreadpy / nflverse** — schedule, play-by-play, and current-season team data
- **FootballDB** — historical team statistics used in the training pipeline

## How it works

### 1. Historical data preparation

The project assembles historical NFL team offensive and defensive statistics and postseason game outcomes. It standardizes historical franchise identifiers and creates one training row per playoff matchup.

The model uses eight **home-minus-away** features:

| Offensive statistics | Defensive statistics |
| --- | --- |
| Points per game | Points allowed per game |
| Rushing yards per game | Rushing yards allowed per game |
| Passing yards per game | Passing yards allowed per game |
| Total yards per game | Total yards allowed per game |

The current training file contains **276 postseason games from the 2002–2025 seasons**. Historical team statistics and the training file are separate from the in-season statistics used to make new predictions.

### 2. Matchup model

The application fits a `RandomForestClassifier` with:

```python
RandomForestClassifier(
    n_estimators=300,
    max_depth=4,
    min_samples_leaf=5,
    random_state=42,
)
```

For a selected season, the application trains on playoff games from **earlier seasons only**. The neutral-site matchup probability is computed by averaging predictions with both team orientations, reducing dependence on the home/away input order. This is a modeling approximation; it is **not** a learned home-field adjustment.

### 3. Power rankings

Each team is matched against the other 31 teams. Its power score is the average predicted neutral-site win probability across those opponents. This score measures relative strength **within the selected season's dataset**; it is not the probability of reaching the playoffs.

### 4. Season and playoff simulations

The application loads completed scores and remaining fixtures for the selected season. Each Monte Carlo iteration:

1. Starts with completed-game records.
2. Simulates each remaining regular-season game using the matchup model.
3. Assigns four division winners and three Wild Card teams per conference using **simplified** standings tiebreakers.
4. Simulates the Wild Card, Divisional, Conference Championship, and Super Bowl rounds, with reseeding in the Divisional round.
5. Accumulates advancement frequencies into estimated probabilities.

The **If the season ended today** view is a separate hypothetical: it seeds the playoffs using current records, then simulates only the postseason. These two forecasts answer different questions.

## Historical model evaluation

Walk-forward testing on playoff games from **2015–2025** produced the following results:

| Metric | Random Forest |
| --- | ---: |
| Games evaluated | 133 |
| Accuracy | **61.65%** |
| Log loss | **0.6365** |
| Brier score | **0.2233** |

The historical home-team baseline achieved approximately **63% accuracy**, with worse log loss and Brier score. Thus, the Random Forest **did not outperform the baseline on accuracy**, but it produced better probability-scoring results in this evaluation.

The sample is relatively small, and the model was evaluated on postseason games with completed-season statistics. These results **do not establish the accuracy or calibration of in-season forecasts**.

## Getting started

### Prerequisites

- Python 3.11 or newer (recommended)
- Internet access for downloading season schedules and generating/updating nflverse data
- The project CSV datasets in the `data/` directory

### Installation

```bash
git clone <https://github.com/AlexPorambo/NFL-Superbowl-Predictor>
cd NFL-Superbowl-Predictor
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run the application

```bash
python -m streamlit run app.py
```

Open the local address shown in your terminal, typically `http://localhost:8501`.

### Update the current season

```bash
python scripts/current_season.py
```

The data-generation script loads current-season team, schedule, and play-by-play information and saves a season statistics CSV. The app recognizes either `data/nfl_stats_YYYY.csv` or `data/nfl_YYYY_stats.csv`.

**Important:** Confirm the output filename and season-selection logic in your local `scripts/current_season.py`; the app supports both naming patterns, but the data script itself must be configured to produce the desired year.

For future seasons, generating a new season CSV makes it available in the app's season selector. Historical model-training data is **not automatically updated** by this step.

## Project structure

```text
NFL-Superbowl-Predictor/
├── app.py                        # Streamlit application
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── .gitignore
├── assets/
│   ├── nfl-logo.png              # Optional locally supplied logo
│   └── screenshots/              # Optional README screenshots
├── data/
│   ├── nfl_historical_stats.csv
│   ├── nfl_game_results.csv
│   ├── nfl_training_data.csv
│   ├── calibration_summary.csv
│   ├── playoff_probabilities_2025.csv
│   └── nfl_2026_stats.csv        # Or nfl_stats_2026.csv
├── models/                       # Optional saved model artifacts
└── scripts/
    ├── scraper.py
    ├── game_data.py
    ├── prepare_data.py
    ├── train_model.py
    ├── evaluate_model.py
    ├── walk_forward.py
    ├── calibration.py
    ├── simulate_playoffs.py
    └── current_season.py
```

The tree shows the main project components. Some additional analysis or diagnostic scripts may be present locally.

## Limitations and responsible interpretation

- **In-season distribution shift:** The classifier is trained on playoff games represented by completed-season team statistics, but current-season predictions may use statistics from only a few games.
- **No official tiebreaker implementation:** Simulated playoff seeds approximate NFL standings rules; they may differ from the league's official seeding.
- **No explicit home-field advantage:** Neutral-site probabilities are used for regular-season and postseason simulations.
- **No injuries or roster changes:** The model does not directly account for player availability, trades, or coaching changes.
- **No point-spread model:** Simulated future results use binary wins and losses rather than projected scores.
- **Data-source comparability:** Historical FootballDB statistics and current nflverse-derived statistics may use different definitions for some yardage metrics.
- **Not a betting tool:** Forecasts are experimental and should not be treated as reliable wagering probabilities.
- **Simulation uncertainty:** Monte Carlo results also vary with the simulation count; the model's own uncertainty is not fully quantified.

## Future improvements

- Train and backtest on **historical week-by-week snapshots**, rather than only completed-season features.
- Implement official NFL division and Wild Card tiebreaking rules.
- Add a calibrated home-field effect and a point-differential or score model.
- Incorporate injuries, rest days, strength of schedule, and roster changes.
- Automate historical dataset updates and schedule refreshes.
- Add team logos, an interactive bracket, and automated tests for the data pipeline and simulations.

## Credits and data

- [nflverse](https://nflverse.nflverse.com/) / [nflreadpy](https://github.com/nflverse/nflreadpy) for football data access
- [FootballDB](https://www.footballdb.com/) for historical team statistical tables
- [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/python/), and [scikit-learn](https://scikit-learn.org/) for application and machine-learning tooling

**Fourth Down Analytics** is an independent educational project. NFL and team names, marks, and logos belong to their respective owners. No affiliation or endorsement is implied.
