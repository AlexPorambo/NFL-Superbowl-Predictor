
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss
)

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

predictions = []

for season in range(2015, 2026):
    train = df[df["season"] < season]
    test = df[df["season"] == season]

    if test.empty:
        continue

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42
    )

    model.fit(train[FEATURES], train["home_win"])

    probabilities = model.predict_proba(
        test[FEATURES]
    )[:, 1]

    for (_, game), probability in zip(
        test.iterrows(), probabilities
    ):
        predictions.append({
            "Season": season,
            "Home": game["home_team"],
            "Away": game["away_team"],
            "Actual": int(game["home_win"]),
            "Predicted_Probability": float(probability)
        })

results = pd.DataFrame(predictions)

print("\nOVERALL MODEL PERFORMANCE")
print("-" * 45)
print("Games evaluated:", len(results))
print(
    "Accuracy:",
    round(accuracy_score(
        results["Actual"],
        results["Predicted_Probability"] >= 0.5
    ), 4)
)
print(
    "Log Loss:",
    round(log_loss(
        results["Actual"],
        results["Predicted_Probability"]
    ), 4)
)
print(
    "Brier Score:",
    round(brier_score_loss(
        results["Actual"],
        results["Predicted_Probability"]
    ), 4)
)

# Group predicted probabilities into bins
bins = np.linspace(0, 1, 6)

results["Probability_Bin"] = pd.cut(
    results["Predicted_Probability"],
    bins=bins,
    include_lowest=True
)

calibration = results.groupby(
    "Probability_Bin",
    observed=True
).agg(
    Games=("Actual", "size"),
    Average_Prediction=("Predicted_Probability", "mean"),
    Actual_Win_Rate=("Actual", "mean")
).reset_index()

print("\nPROBABILITY CALIBRATION")
print("-" * 65)
print(calibration.to_string(index=False))

results.to_csv(
    "data/calibration_predictions.csv",
    index=False
)

calibration.to_csv(
    "data/calibration_summary.csv",
    index=False
)

print("\nCalibration results saved.")
