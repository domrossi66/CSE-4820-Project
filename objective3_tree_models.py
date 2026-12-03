
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

RANDOM_STATE = 42

FEATURES = [
    "FG_PCT_home",
    "FT_PCT_home",
    "FG3_PCT_home",
    "AST_home",
    "REB_home",
    "FG_PCT_away",
    "FT_PCT_away",
    "FG3_PCT_away",
    "AST_away",
    "REB_away"
]

TARGET = "HOME_TEAM_WINS"


def load_data():
    train = pd.read_csv("data/games_train_cleaned.csv")
    test = pd.read_csv("data/games_test_cleaned.csv")

    details = pd.read_csv(
        "data/games_details_cleaned.csv",
        usecols=["GAME_ID", "IS_HOME", "PTS"]
    )

    # Reconstruct game outcomes from player points
    scores = details.groupby(
        ["GAME_ID", "IS_HOME"]
    )["PTS"].sum(min_count=1).unstack()

    scores = scores.dropna(subset=[0, 1])
    scores = scores[scores[0] != scores[1]]

    scores[TARGET] = (
        scores[1] > scores[0]
    ).astype(int)

    # Attach reconstructed labels to test data
    test = test.merge(
        scores[[TARGET]],
        left_on="GAME_ID",
        right_index=True,
        how="left",
        validate="one_to_one"
    )

    assert test[TARGET].notna().all(), "Missing test labels"
    assert train["GAME_ID"].is_unique
    assert test["GAME_ID"].is_unique
    assert not set(train["GAME_ID"]) & set(test["GAME_ID"])

    X_train = train[FEATURES]
    y_train = train[TARGET].astype(int)

    X_test = test[FEATURES]
    y_test = test[TARGET].astype(int)

    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    return X_train, X_test, y_train, y_test


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)

    results = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    print(f"\n{'=' * 60}")
    print(name)
    print(f"{'=' * 60}")

    for metric, value in results.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return results

def tune_models(X_train, y_train):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    dt_params = {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [1, 5, 10],
        "criterion": ["gini", "entropy"]
    }

    rf_params = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 10],
        "min_samples_leaf": [1, 4],
        "max_features": ["sqrt"]
    }

    print("\nTuning Decision Tree...")

    dt_search = GridSearchCV(
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        param_grid=dt_params,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=2
    )

    dt_search.fit(X_train, y_train)

    print("\nBest Decision Tree parameters:")
    print(dt_search.best_params_)
    print("Best CV F1-score:", dt_search.best_score_)

    print("\nTuning Random Forest...")

    rf_search = GridSearchCV(
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        param_grid=rf_params,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=2
    )

    rf_search.fit(X_train, y_train)

    print("\nBest Random Forest parameters:")
    print(rf_search.best_params_)
    print("Best CV F1-score:", rf_search.best_score_)

    return dt_search, rf_search



def main():
    X_train, X_test, y_train, y_test = load_data()

    # Majority-class baseline
    majority_class = y_train.mode().iloc[0]
    majority_predictions = np.full(
        len(y_test), majority_class
    )

    print("\nMajority-class baseline accuracy:",
          accuracy_score(y_test, majority_predictions))

    # Baseline Decision Tree
    decision_tree = DecisionTreeClassifier(
        random_state=RANDOM_STATE
    )

    decision_tree.fit(X_train, y_train)

    # Baseline Random Forest
    random_forest = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    random_forest.fit(X_train, y_train)

    # Evaluate baseline models
    results = []

    results.append(evaluate_model(
        "Baseline Decision Tree",
        decision_tree,
        X_test,
        y_test
    ))

    results.append(evaluate_model(
        "Baseline Random Forest",
        random_forest,
        X_test,
        y_test
    ))

    # Hyperparameter tuning
    dt_search, rf_search = tune_models(
        X_train, y_train
    )

    tuned_dt = dt_search.best_estimator_
    tuned_rf = rf_search.best_estimator_

    # Evaluate tuned models
    results.append(evaluate_model(
        "Tuned Decision Tree",
        tuned_dt,
        X_test,
        y_test
    ))

    results.append(evaluate_model(
        "Tuned Random Forest",
        tuned_rf,
        X_test,
        y_test
    ))

    # Final comparison
    comparison = pd.DataFrame(results)

    print("\nFINAL MODEL COMPARISON:")
    print(comparison.to_string(index=False))

    # Save trained models
    model_dir = Path("models/objective3")
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        tuned_dt,
        model_dir / "decision_tree.joblib",
        compress=3
    )

    joblib.dump(
        tuned_rf,
        model_dir / "random_forest.joblib",
        compress=3
    )

    print("\nTrained models saved successfully.")


if __name__ == "__main__":
    main()