"""Metrics, confusion matrices, ROC and Precision-Recall curves (Report 4.9, 5.3.6).

Run after training:  python -m src.evaluate
"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_curve)

MODELS = {
    "Logistic Regression": "logistic_regression.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest": "random_forest.pkl",
    "Linear SVM": "linear_svm.pkl",
}


def _scores(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)   # Linear SVM


def main(models_dir="models", out_dir="reports"):
    os.makedirs(out_dir, exist_ok=True)
    art = joblib.load(os.path.join(models_dir, "test_artifacts.pkl"))
    X_test, y_test, preds = art["X_test_vec"], art["y_test"], art["preds"]

    rows, cms = [], {}
    for name, y_pred in preds.items():
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-score": f1_score(y_test, y_pred),
        })
        cms[name] = confusion_matrix(y_test, y_pred)
        print(name, "\n", cms[name])
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    print(results.round(4).to_string(index=False))

    # Model comparison bar chart
    ax = results.set_index("Model").plot(kind="bar", figsize=(9, 5), ylim=(0, 1.05))
    ax.set_title("Model Comparison - Accuracy / Precision / Recall / F1")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=150)
    plt.close()

    # Confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (name, cm) in zip(axes.ravel(), cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"])
        ax.set_title(f"{name}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=150)
    plt.close()

    # ROC and PR curves
    plt.figure(figsize=(7, 6))
    for name, fname in MODELS.items():
        clf = joblib.load(os.path.join(models_dir, fname))
        fpr, tpr, _ = roc_curve(y_test, _scores(clf, X_test))
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curves.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, fname in MODELS.items():
        clf = joblib.load(os.path.join(models_dir, fname))
        s = _scores(clf, X_test)
        p, r, _ = precision_recall_curve(y_test, s)
        plt.plot(r, p, label=f"{name} (AP = {average_precision_score(y_test, s):.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves - Model Comparison")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curves.png"), dpi=150)
    plt.close()
    print("Plots and metrics.csv saved in", out_dir)


if __name__ == "__main__":
    main()
