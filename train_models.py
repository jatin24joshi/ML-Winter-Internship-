"""
Week 3: Train and Compare Two Classification Models
Dataset: Titanic
Target: survived (0 = did not survive, 1 = survived)

Run:
    pip install -r requirements.txt
    python train_models.py

The script looks for titanic.csv in this folder. If it is not present,
it downloads the public Titanic CSV from the seaborn-data repository.
"""
from pathlib import Path
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)
DATA_FILE = ROOT / "titanic.csv"
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

def load_data():
    if not DATA_FILE.exists():
        print("titanic.csv not found. Downloading public Titanic dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    df = pd.read_csv(DATA_FILE)

    required = ["survived", "pclass", "sex", "age", "fare", "sibsp"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Keep the same five input features prepared in Week 2.
    df = df[required].copy()
    df["survived"] = pd.to_numeric(df["survived"], errors="coerce")
    df = df.dropna(subset=["survived"])
    df["survived"] = df["survived"].astype(int)
    return df

def main():
    df = load_data()
    X = df[["pclass", "age", "fare", "sibsp", "sex"]]
    y = df["survived"]

    numeric_features = ["pclass", "age", "fare", "sibsp"]
    categorical_features = ["sex"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, min_samples_leaf=2
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Dataset rows: {len(df)}")
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

    results = []
    for name, classifier in models.items():
        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        scores = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0)
        }
        results.append(scores)

        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name} - Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_xticks([0, 1], ["Did not survive", "Survived"])
        ax.set_yticks([0, 1], ["Did not survive", "Survived"])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        fig.savefig(OUTPUT / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close(fig)

        report = classification_report(
            y_test, predictions, zero_division=0, target_names=["Did not survive", "Survived"]
        )
        (OUTPUT / f"{safe_name}_classification_report.txt").write_text(report, encoding="utf-8")
        print(f"\n{name}\n{report}")
        print("Confusion matrix:\n", cm)

    results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
    results_df.to_csv(OUTPUT / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best = results_df.iloc[0]
    print(f"\nBest model by F1 Score: {best['Model']} (F1 = {best['F1 Score']:.4f})")
    print(f"Saved results and confusion matrices in: {OUTPUT}")

if __name__ == "__main__":
    main()
