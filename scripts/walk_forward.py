
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss
)

df = pd.read_csv("data/nfl_training_data.csv")

# Compare feature combinations
base_features = [
    col for col in df.columns
    if col.startswith("diff_")
    and col not in [
        "diff_Point_Differential",
        "diff_Win_Pct",
        "diff_Strength_of_Schedule"
    ]
]

feature_sets = {
    "Original": base_features,
    "Point Differential": base_features + [
        "diff_Point_Differential"
    ],
    "Win Percentage": base_features + [
        "diff_Point_Differential",
        "diff_Win_Pct"
    ],
    "Strength of Schedule": base_features + [
        "diff_Point_Differential",
        "diff_Win_Pct",
        "diff_Strength_of_Schedule"
    ]
}

models = {
    "Logistic Regression": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            C=0.1
        )
    ),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42
    )
}

results = []

for feature_name, features in feature_sets.items():
    for model_name, create_model in models.items():

        all_predictions = []
        all_probabilities = []
        all_actual = []

        for season in range(2015, 2026):

            train = df[df["season"] < season]
            test = df[df["season"] == season]

            if test.empty:
                continue

            model = create_model()

            model.fit(
                train[features],
                train["home_win"]
            )

            probabilities = model.predict_proba(
                test[features]
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            all_predictions.extend(predictions)
            all_probabilities.extend(probabilities)
            all_actual.extend(test["home_win"])

        results.append({
            "Features": feature_name,
            "Model": model_name,
            "Accuracy": accuracy_score(
                all_actual, all_predictions
            ),
            "Log Loss": log_loss(
                all_actual,
                all_probabilities
            ),
            "Brier Score": brier_score_loss(
                all_actual,
                all_probabilities
            )
        })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Log Loss"
)

print("\nWALK-FORWARD MODEL COMPARISON")
print("-" * 75)
print(results_df.to_string(index=False))

results_df.to_csv(
    "data/walk_forward_results.csv",
    index=False
)

print("\nSaved results to data/walk_forward_results.csv")
