"""
Week 4: Improve and Present – Titanic Survival Prediction
Runs a baseline Random Forest, GridSearchCV tuning, and feature engineering.
Outputs are saved in ./outputs.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def load_data():
    # Seaborn's Titanic dataset has 891 rows. Select the same core variables
    # used in the earlier project, then engineer fare_per_person.
    df = sns.load_dataset("titanic")
    required = ["survived", "pclass", "sex", "age", "fare", "sibsp"]
    df = df[required].copy()
    df["sex"] = df["sex"].astype("object")
    return df

def build_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ])

def scores(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4)
    }

def main():
    df = load_data()
    y = df.pop("survived")
    X = df.copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    numeric = ["pclass", "age", "fare", "sibsp"]
    categorical = ["sex"]

    # Baseline Random Forest
    baseline_pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE))
    ])
    baseline_pipe.fit(X_train, y_train)
    baseline_pred = baseline_pipe.predict(X_test)
    baseline_scores = scores(y_test, baseline_pred)

    # Improvement 1: hyperparameter tuning with GridSearchCV
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2]
    }
    grid = GridSearchCV(
        baseline_pipe, param_grid=param_grid, cv=5,
        scoring="f1", n_jobs=-1, refit=True
    )
    grid.fit(X_train, y_train)
    tuned_model = grid.best_estimator_
    tuned_pred = tuned_model.predict(X_test)
    tuned_scores = scores(y_test, tuned_pred)

    # Improvement 2: add fare_per_person and tune the same model family
    X_fe = X.copy()
    X_fe["fare_per_person"] = X_fe["fare"] / (X_fe["sibsp"] + 1)
    X_train_fe, X_test_fe, y_train_fe, y_test_fe = train_test_split(
        X_fe, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    numeric_fe = ["pclass", "age", "fare", "sibsp", "fare_per_person"]
    engineered_pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric_fe, categorical)),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE))
    ])
    engineered_grid = GridSearchCV(
        engineered_pipe,
        param_grid={
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2]
        },
        cv=5, scoring="f1", n_jobs=-1, refit=True
    )
    engineered_grid.fit(X_train_fe, y_train_fe)
    engineered_model = engineered_grid.best_estimator_
    engineered_pred = engineered_model.predict(X_test_fe)
    engineered_scores = scores(y_test_fe, engineered_pred)

    comparison = pd.DataFrame([
        {"model": "Baseline Random Forest", **baseline_scores},
        {"model": "GridSearchCV Random Forest", **tuned_scores},
        {"model": "GridSearchCV + fare_per_person", **engineered_scores}
    ])
    comparison.to_csv(OUT / "model_comparison.csv", index=False)

    results = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "baseline_random_forest": baseline_scores,
        "gridsearch_random_forest": tuned_scores,
        "feature_engineering_plus_gridsearch": engineered_scores,
        "best_grid_parameters": grid.best_params_,
        "best_engineered_grid_parameters": engineered_grid.best_params_,
        "best_final_model": (
            "GridSearchCV + fare_per_person"
            if engineered_scores["f1_score"] >= tuned_scores["f1_score"]
            else "GridSearchCV Random Forest"
        )
    }
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\\nMODEL COMPARISON")
    print(comparison.to_string(index=False))
    print("\\nBest tuned parameters:", grid.best_params_)
    print("Best engineered parameters:", engineered_grid.best_params_)
    print("\\nClassification report (best engineered model):")
    print(classification_report(y_test_fe, engineered_pred, zero_division=0))

    # Feature importance: extract transformed feature names and importances
    final_model = engineered_model
    pre = final_model.named_steps["preprocess"]
    rf = final_model.named_steps["model"]
    feature_names = pre.get_feature_names_out()
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(12)
    importances.to_csv(OUT / "feature_importance.csv", header=["importance"])

    plt.figure(figsize=(9, 5))
    importances.sort_values().plot(kind="barh")
    plt.title("Top Feature Importances – Random Forest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=200)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(y_test_fe, engineered_pred)
    plt.title("Confusion Matrix – Engineered Random Forest")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=200)
    plt.close()

    comparison.set_index("model")[["accuracy", "precision", "recall", "f1_score"]].plot(
        kind="bar", figsize=(10, 5), ylim=(0, 1)
    )
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "model_comparison.png", dpi=200)
    plt.close()

    print(f"\\nAll outputs saved in: {OUT.resolve()}")

if __name__ == "__main__":
    main()
