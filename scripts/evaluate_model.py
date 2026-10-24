
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss
)

df = pd.read_csv("data/nfl_training_data.csv")

# Use the same held-out seasons as training evaluation
test = df[
    (df["season"] >= 2021) &
    (df["season"] <= 2025)
].copy()

bundle = joblib.load("models/nfl_playoff_model.joblib")
model = bundle["model"]
features = bundle["features"]

# Important: the saved model was retrained on all seasons,
# including these test games. Its scores are NOT held-out scores.
# Refit a fresh model on earlier seasons for a fair comparison.
from sklearn.base import clone

train = df[df["season"] <= 2020]

evaluation_model = clone(model)
evaluation_model.fit(
    train[features],
    train["home_win"]
)

probabilities = evaluation_model.predict_proba(
    test[features]
)[:, 1]

predictions = (probabilities >= 0.5).astype(int)

# Baseline: always predict home team wins
baseline_predictions = [1] * len(test)

# Baseline probability estimated from training seasons
home_win_rate = train["home_win"].mean()
baseline_probabilities = [home_win_rate] * len(test)

print("\nMODEL EVALUATION")
print("-" * 45)

print("Model accuracy:",
      round(accuracy_score(test["home_win"], predictions), 3))

print("Baseline accuracy:",
      round(accuracy_score(test["home_win"], baseline_predictions), 3))

print("Model log loss:",
      round(log_loss(test["home_win"], probabilities), 3))

print("Baseline log loss:",
      round(log_loss(test["home_win"], baseline_probabilities), 3))

print("Model Brier score:",
      round(brier_score_loss(test["home_win"], probabilities), 3))

print("Baseline Brier score:",
      round(brier_score_loss(test["home_win"], baseline_probabilities), 3))

print("\nTest games:", len(test))
print("Training home win rate:", round(home_win_rate, 3))
