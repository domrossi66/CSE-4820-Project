# Selected the best model from part2.py to use in our GUI

import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load game dataset
games = pd.read_csv("../data/games_train_cleaned.csv")

# Five home-team statistics
features = [
    "FG_PCT_home",
    "FT_PCT_home",
    "FG3_PCT_home",
    "AST_home",
    "REB_home"
]

# Prediction target
target = "HOME_TEAM_WINS"

# Keep only the required columns
df = games[features + [target]].copy()

# Convert columns to numeric values
for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows without a known outcome
df = df.dropna(subset=[target])

# Remove invalid target values
df = df[df[target].isin([0, 1])]

# Create X and y
X = df[features]
y = df[target].astype(int)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create classifiers
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearSVC(
            C=1.0,
            max_iter=3000,
            random_state=42
        ))
    ])
}

# Compare models
results = {}

for name, model in models.items():

    print("\n", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results[name] = {
        "model": model,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print(classification_report(
        y_test,
        predictions,
        target_names=["Loss", "Win"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Find the best model based on accuracy
best_name = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

best_result = results[best_name]

print("\nBEST MODEL")
print("Classifier:", best_name)
print("Accuracy:", round(best_result["accuracy"], 4))
print("Precision:", round(best_result["precision"], 4))
print("Recall:", round(best_result["recall"], 4))
print("F1 Score:", round(best_result["f1"], 4))

# Save the winning model
model_data = {
    "model": best_result["model"],
    "features": features,
    "classifier": best_name
}

joblib.dump(
    model_data,
    Path(__file__).resolve().parent / "best_nba_model.joblib"
)

print("\nWinning model saved successfully!")
