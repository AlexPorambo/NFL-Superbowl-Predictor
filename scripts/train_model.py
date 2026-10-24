
import pandas as pd
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss
)
import joblib

from pathlib import Path

DATA_PATH = "data/nfl_training_data.csv"

df = pd.read_csv(DATA_PATH)

features = [
    col for col in df.columns
    if col.startswith("diff_")
]

# Chronological split: no random shuffling
train = df[df["season"] <= 2020].copy()
test = df[
    (df["season"] >= 2021) &
    (df["season"] <= 2025)
].copy()

X_train = train[features]
y_train = train["home_win"]

X_test = test[features]
y_test = test["home_win"]

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            C=0.1
        )
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42
    )
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    loss = log_loss(y_test, probabilities, labels=[0, 1])
    brier = brier_score_loss(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Log Loss": loss,
        "Brier Score": brier
    })

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Log Loss: {loss:.3f}")
    print(f"Brier Score: {brier:.3f}")

results_df = pd.DataFrame(results)
print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select model by probability quality
best_name = results_df.sort_values(
    "Log Loss"
).iloc[0]["Model"]

print(f"\nBest model: {best_name}")

# Retrain the selected model on all historical data
best_model = models[best_name]
best_model.fit(df[features], df["home_win"])

Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": best_model,
        "features": features,
        "model_name": best_name
    },
    "models/nfl_playoff_model.joblib"
)

print("\nSaved model to models/nfl_playoff_model.joblib")
