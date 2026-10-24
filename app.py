
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NFL Super Bowl Predictor",
    page_icon="🏈",
    layout="wide"
)

DATA_DIR = Path(__file__).resolve().parent / "data"

SEASON = 2025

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
    "Washington Commanders": "WAS"
}

NAME_BY_ABBR = {
    abbreviation: name
    for name, abbreviation in TEAM_MAPPING.items()
}


# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    probabilities = pd.read_csv(
        DATA_DIR / "playoff_probabilities_2025.csv"
    )

    stats = pd.read_csv(
        DATA_DIR / "nfl_historical_stats.csv"
    )

    calibration = pd.read_csv(
        DATA_DIR / "calibration_summary.csv"
    )

    training = pd.read_csv(
        DATA_DIR / "nfl_training_data.csv"
    )

    stats_2026 = pd.read_csv(
    DATA_DIR / "nfl_2026_stats.csv"
    )
    return probabilities, stats, calibration, training, stats_2026


@st.cache_resource
def get_model(training_data, prediction_season):
    historical = training_data[
        training_data["season"] < prediction_season
    ]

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

    return model

# Load datasets
probabilities, stats, calibration, training, stats_2026 = load_data()


model_2025 = get_model(training, 2025)
model_2026 = get_model(training, 2026)

season_stats = stats[stats["Season"] == SEASON].copy()

season_stats["Abbreviation"] = (
    season_stats["Team"].map(TEAM_MAPPING)
)

team_stats = season_stats.set_index("Abbreviation")


# --------------------------------------------------
# PREDICTION FUNCTIONS
# --------------------------------------------------

def predict_matchup(home, away, selected_stats, selected_model):
    home_data = selected_stats.loc[home]
    away_data = selected_stats.loc[away]

    differences = [
        home_data[feature] - away_data[feature]
        for feature in FEATURES
    ]

    matchup = pd.DataFrame(
        [differences],
        columns=DIFF_FEATURES
    )

    return float(
        selected_model.predict_proba(matchup)[0, 1]
    )


def neutral_probability(team_a, team_b, selected_stats, selected_model):
    p_a = predict_matchup(
        team_a, team_b, selected_stats, selected_model
    )

    p_b = predict_matchup(
        team_b, team_a, selected_stats, selected_model
    )

    return (p_a + (1 - p_b)) / 2

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏈 NFL Predictor")

page = st.sidebar.radio(
    "Navigation",
    [
        "Super Bowl Predictions",
        "Matchup Predictor",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Model:** Random Forest")
st.sidebar.write("**Season:** 2025")
st.sidebar.write("**Simulations:** 10,000")

st.sidebar.caption(
    "Historical demonstration using completed "
    "2025 regular-season statistics."
)


# --------------------------------------------------
# PAGE 1: SUPER BOWL PREDICTIONS
# --------------------------------------------------

if page == "Super Bowl Predictions":

    st.title("🏆 Super Bowl Predictor")

    st.write(
        "Machine learning-powered championship "
        "probabilities based on 10,000 simulated "
        "NFL playoff brackets."
    )

    top_three = probabilities.sort_values(
        "Champion",
        ascending=False
    ).head(3)

    cols = st.columns(3)

    for col, (_, team) in zip(
        cols, top_three.iterrows()
    ):
        with col:
            st.metric(
                label=NAME_BY_ABBR.get(
                    team["Team"], team["Team"]
                ),
                value=f"{team['Champion']:.2%}"
            )

    st.divider()

    st.subheader("Championship Probabilities")

    chart_data = probabilities.copy()

    chart_data["Team_Name"] = chart_data[
        "Team"
    ].map(NAME_BY_ABBR)

    chart_data["Championship_Pct"] = (
        chart_data["Champion"] * 100
    )

    fig = px.bar(
        chart_data.sort_values("Champion"),
        x="Championship_Pct",
        y="Team_Name",
        orientation="h",
        labels={
            "Championship_Pct": "Championship Probability (%)",
            "Team_Name": "Team"
        },
        color="Championship_Pct",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        height=600,
        showlegend=False,
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Playoff Advancement Probabilities")

    selected_team = st.selectbox(
        "Select a playoff team",
        probabilities["Team"].tolist(),
        format_func=lambda team: NAME_BY_ABBR.get(
            team, team
        )
    )

    team = probabilities[
        probabilities["Team"] == selected_team
    ].iloc[0]

    round_cols = st.columns(4)

    rounds = {
        "Divisional": "Divisional",
        "Conference": "Conference Championship",
        "Super_Bowl": "Super Bowl",
        "Champion": "Champion"
    }

    for col, (key, label) in zip(
        round_cols, rounds.items()
    ):
        col.metric(
            label,
            f"{team[key]:.2%}"
        )

    st.divider()

    st.subheader("Complete Playoff Rankings")

    display = probabilities.copy()

    display["Team"] = display["Team"].map(
        NAME_BY_ABBR
    )

    for column in [
        "Divisional",
        "Conference",
        "Super_Bowl",
        "Champion"
    ]:
        display[column] *= 100

    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Divisional": st.column_config.NumberColumn(
                "Divisional (%)", format="%.2f"
            ),
            "Conference": st.column_config.NumberColumn(
                "Conference (%)", format="%.2f"
            ),
            "Super_Bowl": st.column_config.NumberColumn(
                "Super Bowl (%)", format="%.2f"
            ),
            "Champion": st.column_config.NumberColumn(
                "Champion (%)", format="%.2f"
            )
        }
    )


# --------------------------------------------------
# PAGE 2: MATCHUP PREDICTOR
# --------------------------------------------------


elif page == "Matchup Predictor":

    st.title("⚔️ NFL Matchup Predictor")

    season = st.segmented_control(
        "Select Season",
        options=[2025, 2026],
        default=2026
    )

    if season == 2026:
        selected_stats = stats_2026.set_index("Team")
        selected_model = model_2026

        st.info(
            "2026 predictions use current regular-season statistics. "
            "These are provisional estimates from a model trained "
            "on completed-season data, not yet validated for "
            "in-season forecasting."
        )

    else:
        selected_stats = team_stats
        selected_model = model_2025

        st.caption(
            "Historical matchup predictions using completed "
            "2025 regular-season statistics."
        )

    available_teams = sorted(
        team for team in selected_stats.index
        if isinstance(team, str)
    )

    col1, col2 = st.columns(2)

    with col1:
        team_a = st.selectbox(
            "Team A",
            available_teams,
            index=available_teams.index("SEA"),
            format_func=lambda team: NAME_BY_ABBR.get(
                team, team
            )
        )

    with col2:
        team_b = st.selectbox(
            "Team B",
            available_teams,
            index=available_teams.index("DEN"),
            format_func=lambda team: NAME_BY_ABBR.get(
                team, team
            )
        )

    if team_a == team_b:
        st.warning("Please select two different teams.")

    else:
        neutral = st.checkbox(
            "Neutral-site matchup",
            value=True
        )

        if neutral:
            p_a = neutral_probability(
                team_a,
                team_b,
                selected_stats,
                selected_model
            )

        else:
            p_a = predict_matchup(
                team_a,
                team_b,
                selected_stats,
                selected_model
            )

        p_b = 1 - p_a

        st.divider()

        result_a, result_b = st.columns(2)

        with result_a:
            st.subheader(NAME_BY_ABBR[team_a])
            st.metric(
                "Win Probability",
                f"{p_a:.1%}"
            )

        with result_b:
            st.subheader(NAME_BY_ABBR[team_b])
            st.metric(
                "Win Probability",
                f"{p_b:.1%}"
            )

        st.progress(p_a)

        favorite = team_a if p_a >= 0.5 else team_b

        st.success(
            f"Model favorite: {NAME_BY_ABBR[favorite]}"
        )

        st.caption(
            "Neutral-site predictions average both team "
            "orientations. The model does not explicitly "
            "account for home-field advantage."
            if neutral else
            "Team A is designated as the home team, "
            "although home-field advantage is not "
            "explicitly modeled."
        )

        st.divider()

        st.subheader("Team Statistical Comparison")

        comparison = pd.DataFrame({
            NAME_BY_ABBR[team_a]: [
                selected_stats.loc[team_a, feature]
                for feature in FEATURES
            ],
            NAME_BY_ABBR[team_b]: [
                selected_stats.loc[team_b, feature]
                for feature in FEATURES
            ]
        }, index=[
            "Points Per Game",
            "Rushing Yards Per Game",
            "Passing Yards Per Game",
            "Total Yards Per Game",
            "Points Allowed Per Game",
            "Rushing Yards Allowed Per Game",
            "Passing Yards Allowed Per Game",
            "Total Yards Allowed Per Game"
        ])

        st.dataframe(
            comparison.round(2),
            use_container_width=True
        )

    if season == 2026:
        st.caption(
            "Statistics are loaded from the latest saved "
            "2026 dataset. Run scripts/current_season.py "
            "and refresh the app to update them."
        )


# --------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Historical walk-forward validation "
        "across the 2015–2025 NFL playoffs."
    )

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "Accuracy", "61.65%"
    )

    metric_cols[1].metric(
        "Log Loss", "0.6365"
    )

    metric_cols[2].metric(
        "Brier Score", "0.2233"
    )

    st.divider()

    st.subheader("Probability Calibration")

    st.write(
        "Comparing average predicted win "
        "probabilities against actual outcomes."
    )

    fig = px.scatter(
        calibration,
        x="Average_Prediction",
        y="Actual_Win_Rate",
        size="Games",
        hover_data=["Games"],
        labels={
            "Average_Prediction": "Predicted Win Rate",
            "Actual_Win_Rate": "Actual Win Rate"
        }
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(
            color="gray",
            dash="dash"
        )
    )

    fig.update_layout(
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        calibration,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "The model was evaluated on 133 playoff "
        "games using walk-forward validation. "
        "Calibration estimates are uncertain, "
        "especially in bins with very few games."
    )
