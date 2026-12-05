
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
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
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

players = pd.read_csv("data/games_details_cleaned.csv")
games = pd.read_csv("data/games_train_cleaned.csv")

# Standardize GAME_ID
players["GAME_ID"] = players["GAME_ID"].astype(str)
games["GAME_ID"] = games["GAME_ID"].astype(str)

# Find columns that exist in both datasets
overlapping_columns = (
    set(players.columns) & set(games.columns)
) - {"GAME_ID"}

print("Duplicate columns:", overlapping_columns)

# Remove overlapping columns from player dataset
players = players.drop(
    columns=list(overlapping_columns)
)

# Merge datasets
df = pd.merge(
    players,
    games,
    on="GAME_ID",
    how="inner",
    validate="many_to_one"
)

print("Merged dataset shape:", df.shape)
print("\nMerged columns:")
print(df.columns.tolist())
# 1 = Win
# 0 = Loss

home_win = pd.to_numeric(
    df["HOME_TEAM_WINS"], errors="coerce"
)

is_home = df["TEAM_ID"] == df["HOME_TEAM_ID"]
is_away = df["TEAM_ID"] == df["VISITOR_TEAM_ID"]

valid_team = is_home | is_away

df = df.loc[valid_team & home_win.isin([0, 1])].copy()

home_win = pd.to_numeric(
    df["HOME_TEAM_WINS"], errors="coerce"
)

is_home = df["TEAM_ID"] == df["HOME_TEAM_ID"]
is_away = df["TEAM_ID"] == df["VISITOR_TEAM_ID"]

df["WIN"] = np.where(
    is_home,
    home_win,
    1 - home_win
).astype(int)

print("\nWin/Loss Distribution:")
print(df["WIN"].value_counts())


# Individual player statistics

player_features = [
    "MIN",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TO",
    "PF",
    "PTS"
]


team_features = [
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

# Verify required columns exist
missing_player = [
    col for col in player_features if col not in df.columns
]

missing_team = [
    col for col in team_features if col not in df.columns
]

if missing_player or missing_team:
    raise ValueError(
        f"Missing player columns: {missing_player}\n"
        f"Missing team columns: {missing_team}"
    )

# Create feature sets
X_A = df[player_features].apply(
    pd.to_numeric, errors="coerce"
)

X_B = df[player_features + team_features].apply(
    pd.to_numeric, errors="coerce"
)

y = df["WIN"]



splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X_A, y, groups=df["GAME_ID"])
)

X_A_train = X_A.iloc[train_idx]
X_A_test = X_A.iloc[test_idx]

X_B_train = X_B.iloc[train_idx]
X_B_test = X_B.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining samples:", len(train_idx))
print("Testing samples:", len(test_idx))



def create_models():

    return {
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
])  }


results = []
all_predictions = {}

experiments = {
    "Model A - Player Only": (X_A_train, X_A_test),
    "Model B - Player + Team": (X_B_train, X_B_test)
}

for experiment_name, (X_train, X_test) in experiments.items():

    print(experiment_name)

    models = create_models()

    for model_name, model in models.items():

        print(model_name)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.decision_function(X_test)

        key = experiment_name + " - " + model_name
        all_predictions[key] = y_pred

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        auc = roc_auc_score(y_test, y_prob)

        results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": auc
        })

        print(classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Loss", "Win"],
            zero_division=0
        ))



results_df = pd.DataFrame(results)


print(
    results_df.round(4).to_string(index=False)
)



fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 10)
)

for ax, (name, predictions) in zip(
    axes.flatten(),
    all_predictions.items()
):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Loss", "Win"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()
plt.show()



metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]

for metric in metrics:

    plt.figure(figsize=(10, 5))

    plt.bar(
        results_df["Experiment"] + "\n" +
        results_df["Model"],
        results_df[metric]
    )

    plt.title(metric + " Comparison")
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.xticks(rotation=15, ha="right")

    plt.tight_layout()
    plt.show()



best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("BEST MODEL")

print("Experiment:", best_model["Experiment"])
print("Classifier:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1 Score:", round(best_model["F1 Score"], 4))
print("ROC AUC:", round(best_model["ROC AUC"], 4))
