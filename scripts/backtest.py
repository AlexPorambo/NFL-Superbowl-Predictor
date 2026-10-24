
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss
)

# Load dataset
df = pd.read_csv("data/nfl_training_data.csv")

FEATURES = [
    "diff_Off_PPG",
    "diff_Off_Rush_YPG",
    "diff_Off_Pass_YPG",
    "diff_Off_Total_YPG",
    "diff_Def_PPG",
    "diff_Def_Rush_YPG",
    "diff_Def_Pass_YPG",
    "diff_Def_Total_YPG"
]

START_SEASON = 2015
END_SEASON = 2025

results = []

for season in range(START_SEASON, END_SEASON + 1):

    train = df[df["season"] < season]
    test = df[df["season"] == season]

    if test.empty:
        continue

    X_train = train[FEATURES]
    y_train = train["home_win"]

    X_test = test[FEATURES]
    y_test = test["home_win"]

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            random_state=42
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                C=0.1
            )
        )
    }

    # Train and evaluate each model
    for name, model in models.items():

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        results.append({
            "Season": season,
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Log_Loss": log_loss(
                y_test,
                probabilities,
                labels=[0, 1]
            ),
            "Brier": brier_score_loss(
                y_test,
                probabilities
            )
        })

    # Historical home-win-rate baseline
    home_rate = y_train.mean()

    baseline_probabilities = np.full(
        len(y_test),
        home_rate
    )

    results.append({
        "Season": season,
        "Model": "Home Win Baseline",
        "Accuracy": accuracy_score(
            y_test,
            np.ones(len(y_test))
        ),
        "Log_Loss": log_loss(
            y_test,
            baseline_probabilities,
            labels=[0, 1]
        ),
        "Brier": brier_score_loss(
            y_test,
            baseline_probabilities
        )
    })

# Save yearly results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/backtest_yearly.csv",
    index=False
)

# Summary across seasons
summary = results_df.groupby("Model")[
    ["Accuracy", "Log_Loss", "Brier"]
].mean()

summary = summary.sort_values("Log_Loss")

print("\nHISTORICAL PLAYOFF BACKTEST (2015-2025)")
print("-" * 65)
print(summary.round(4).to_string())

print("\nYEAR-BY-YEAR RANDOM FOREST PERFORMANCE")
print("-" * 65)

rf_results = results_df[
    results_df["Model"] == "Random Forest"
]

print(
    rf_results[
        ["Season", "Accuracy", "Log_Loss", "Brier"]
    ].round(4).to_string(index=False)
)

print("\nSaved results to data/backtest_yearly.csv")
