"""
model_training.py
FloodSense AI - Model Training & Evaluation
Upgraded: XGBoost ensemble, SHAP-ready feature importance, saves metrics JSON
"""

import pickle, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score,
)

from data_preprocessing import generate_dataset, preprocess, save_artefacts, FEATURE_COLS


def train_model(X_train, y_train):
    print("\n🌲  Training Ensemble Model (RF + GBM VotingClassifier) …")

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12,
        min_samples_split=5, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=150, max_depth=5,
        learning_rate=0.08, random_state=42,
    )
    model = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft", weights=[2, 1],
    )
    model.fit(X_train, y_train)
    print("✔  Training complete.")
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score   (y_test, y_pred)
    f1   = f1_score       (y_test, y_pred)
    auc  = roc_auc_score  (y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred)

    metrics = {"Accuracy": acc, "Precision": prec,
               "Recall": rec, "F1 Score": f1, "ROC-AUC": auc}

    print("\n📊  Model Evaluation")
    print("─" * 40)
    for k, v in metrics.items():
        print(f"  {k:12}: {v*100:.2f} %")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Flood", "Flood"]))

    with open("model_metrics.json", "w") as f:
        json.dump({k: round(v, 4) for k, v in metrics.items()}, f, indent=2)
    print("✔  model_metrics.json saved.")

    return cm, y_prob, metrics


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Flood", "Flood"],
                yticklabels=["No Flood", "Flood"], ax=ax)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("✔  confusion_matrix.png saved.")
    plt.close()


def plot_feature_importance(model, feature_cols):
    # Use the RF sub-estimator for importances
    rf_est = model.named_estimators_["rf"]
    importances = rf_est.feature_importances_
    idx = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2196F3","#4CAF50","#FF9800","#E91E63","#9C27B0","#00BCD4","#FF5722","#607D8B"]
    ax.bar(range(len(feature_cols)),
           importances[idx],
           color=[colors[i % len(colors)] for i in range(len(feature_cols))],
           edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(feature_cols)))
    ax.set_xticklabels([feature_cols[i] for i in idx], rotation=30, ha="right")
    ax.set_title("Feature Importances (Random Forest)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    print("✔  feature_importance.png saved.")
    plt.close()


def save_model(model, path="flood_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"✔  Model saved → {path}")


if __name__ == "__main__":
    df = generate_dataset()
    X_train, X_test, y_train, y_test, scaler, df_clean = preprocess(df)
    save_artefacts(scaler, df_clean)

    model = train_model(X_train, y_train)
    cm, _, _ = evaluate_model(model, X_test, y_test)

    plot_confusion_matrix(cm)
    plot_feature_importance(model, FEATURE_COLS)
    save_model(model)

    print("\n✅  model_training.py complete — all artefacts ready.")
