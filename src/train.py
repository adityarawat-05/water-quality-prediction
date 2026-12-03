from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "water_potability.csv"
MODEL_DIR = ROOT / "models"
VIZ_DIR = ROOT / "visualizations"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]


def plot_confusion_matrix(cm, title, path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-potable", "Potable"],
        yticklabels=["Non-potable", "Potable"],
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    sns.set_theme(style="whitegrid")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    if df.duplicated().sum():
        df = df.drop_duplicates().reset_index(drop=True)

    X = df[FEATURES]
    y = df["Potability"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=42
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=42, max_depth=8
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }

    results = []
    for name, classifier in models.items():
        preprocessor = build_preprocessor(FEATURES)
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("classifier", classifier)]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics = {
            "Model": name.replace("_", " ").title(),
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
        }
        results.append(metrics)
        joblib.dump(pipeline, MODEL_DIR / f"{name}.pkl")
        print(f"\n{name}\n{classification_report(y_test, predictions, digits=4)}")
        plot_confusion_matrix(
            confusion_matrix(y_test, predictions),
            f"{metrics['Model']} - Confusion Matrix",
            VIZ_DIR / f"{name}_confusion_matrix.png",
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(VIZ_DIR / "model_comparison.csv", index=False)

    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    plot_df = results_df.set_index("Model")[metric_names]
    ax = plot_df.plot(kind="bar", figsize=(10, 6), ylim=(0, 1))
    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "model_comparison.png", dpi=150)
    plt.close()

    best_row = results_df.sort_values(
        ["F1-score", "Accuracy"], ascending=False
    ).iloc[0]
    best_name = best_row["Model"].lower().replace(" ", "_")
    best_pipeline = joblib.load(MODEL_DIR / f"{best_name}.pkl")
    joblib.dump(best_pipeline, MODEL_DIR / "best_model.pkl")

    for name in ("decision_tree", "random_forest"):
        pipeline = joblib.load(MODEL_DIR / f"{name}.pkl")
        importances = pipeline.named_steps["classifier"].feature_importances_
        order = np.argsort(importances)[::-1]
        plt.figure(figsize=(9, 6))
        plt.barh(
            np.array(FEATURES)[order][::-1],
            importances[order][::-1],
        )
        title = name.replace("_", " ").title()
        plt.title(f"{title} - Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(VIZ_DIR / f"{name}_feature_importance.png", dpi=150)
        plt.close()

    print("\nModel comparison:\n", results_df.to_string(index=False))
    print("\nBest model:", best_row["Model"])


if __name__ == "__main__":
    main()
