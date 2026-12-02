"""TF-IDF, 80:20 split and training of four classifiers (Report 4.6-4.8, 5.3.4-5.3.5).

Run:  python -m src.train_models [--data-dir data/raw] [--max-features N]
"""
import argparse
import os

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import load_dataset


def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "Linear SVM": LinearSVC(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--max-features", type=int, default=None,
                    help="Limit TF-IDF vocabulary (saves RAM / time; report used no limit)")
    ap.add_argument("--models-dir", default="models")
    args = ap.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    print("Loading and cleaning data ...")
    df = load_dataset(args.data_dir)
    print("Dataset shape:", df.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.20, random_state=42, stratify=df["label"])

    tfidf = TfidfVectorizer(max_features=args.max_features)
    X_train_vec = tfidf.fit_transform(X_train)      # fit on training data only
    X_test_vec = tfidf.transform(X_test)

    models = build_models()
    preds, scores = {}, []
    for name, clf in models.items():
        print(f"Training {name} ...")
        clf.fit(X_train_vec, y_train)
        preds[name] = clf.predict(X_test_vec)
        acc = accuracy_score(y_test, preds[name])
        scores.append((name, acc))
        print(f"  accuracy = {acc:.4f}")

    # Persist everything the evaluation step and the app need.
    joblib.dump(tfidf, os.path.join(args.models_dir, "tfidf.pkl"))
    for name, clf in models.items():
        joblib.dump(clf, os.path.join(args.models_dir, name.replace(" ", "_").lower() + ".pkl"))
    joblib.dump({"X_test_vec": X_test_vec, "y_test": y_test.values, "preds": preds},
                os.path.join(args.models_dir, "test_artifacts.pkl"))

    # LIME needs predict_proba on raw text. Linear SVM has none, so the deployed model
    # is a calibrated Linear SVM (Report 5.3.7). It keeps SVM accuracy and adds probabilities.
    calibrated = CalibratedClassifierCV(LinearSVC(), cv=3)
    calibrated.fit(X_train_vec, y_train)
    pipe = make_pipeline(tfidf, calibrated)
    joblib.dump(pipe, os.path.join(args.models_dir, "model_pipeline.pkl"))
    print("Calibrated Linear SVM test accuracy:",
          round(accuracy_score(y_test, calibrated.predict(X_test_vec)), 4))

    pd.DataFrame(scores, columns=["Model", "Accuracy"]).to_csv(
        "reports/accuracy_summary.csv", index=False)
    print("Saved models to", args.models_dir)


if __name__ == "__main__":
    main()
