
from pathlib import Path
import sys
import json
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# Make imports work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import load_reviews

REPORT_DIR = PROJECT_ROOT / "reports"
RESULTS_PATH = REPORT_DIR / "model_comparison.json"

RANDOM_STATE = 42


def main():
    total_start = time.perf_counter()

    print("=" * 65)
    print("IMDb SENTIMENT ANALYSIS - FOUR MODEL COMPARISON")
    print("=" * 65)

    # 1. Load only the official training split.
    texts, labels = load_reviews("train")

    # 2. Create one consistent, stratified validation split.
    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print(f"\nTraining reviews:   {len(X_train):,}")
    print(f"Validation reviews: {len(X_val):,}")

    # 3. Fit TF-IDF on training data only.
    # Share these same features across all four classifiers.
    print("\nBuilding TF-IDF features...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        max_features=30_000,
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    print(f"Training matrix:   {X_train_vec.shape}")
    print(f"Validation matrix: {X_val_vec.shape}")

    # 4. Define the four models.
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),

        "Logistic Regression": LogisticRegression(
            C=4.0,
            solver="liblinear",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=25,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=2,
            random_state=RANDOM_STATE,
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            random_state=RANDOM_STATE,
            max_iter=5000,
        ),
    }

    results = []

    # 5. Train and evaluate each model on identical features.
    for name, model in models.items():
        print("\n" + "=" * 65)
        print(f"Training: {name}")

        start = time.perf_counter()
        model.fit(X_train_vec, y_train)
        train_seconds = time.perf_counter() - start

        predictions = model.predict(X_val_vec)

        # Use decision scores where available; otherwise probabilities.
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X_val_vec)
        else:
            scores = model.predict_proba(X_val_vec)[:, 1]

        result = {
            "model": name,
            "accuracy": float(
                accuracy_score(y_val, predictions)
            ),
            "precision": float(
                precision_score(
                    y_val, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_val, predictions, zero_division=0
                )
            ),
            "f1_score": float(
                f1_score(
                    y_val, predictions, zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y_val, scores)
            ),
            "training_seconds": round(train_seconds, 2),
        }

        results.append(result)

        print(f"Accuracy:       {result['accuracy']:.4%}")
        print(f"Precision:      {result['precision']:.4%}")
        print(f"Recall:         {result['recall']:.4%}")
        print(f"F1-score:       {result['f1_score']:.4%}")
        print(f"ROC-AUC:        {result['roc_auc']:.4f}")
        print(f"Training time:  {train_seconds:.2f} seconds")

    # 6. Rank by validation F1-score.
    results.sort(key=lambda item: item["f1_score"], reverse=True)

    print("\n" + "=" * 90)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 90)
    print(
        f"{'Model':25} {'Accuracy':>10} {'Precision':>10} "
        f"{'Recall':>10} {'F1':>10} {'ROC-AUC':>10}"
    )
    print("-" * 90)

    for result in results:
        print(
            f"{result['model']:25} "
            f"{result['accuracy']:>9.2%} "
            f"{result['precision']:>9.2%} "
            f"{result['recall']:>9.2%} "
            f"{result['f1_score']:>9.2%} "
            f"{result['roc_auc']:>10.4f}"
        )

    # 7. Save results without overwriting existing reports.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset": "IMDb Large Movie Review Dataset",
                "training_samples": len(X_train),
                "validation_samples": len(X_val),
                "tfidf_features": X_train_vec.shape[1],
                "ranking_metric": "validation_f1_score",
                "results": results,
            },
            file,
            indent=4,
        )

    print(f"\nBest validation model: {results[0]['model']}")
    print(f"Best validation F1:    {results[0]['f1_score']:.4%}")
    print(f"Results saved to:      {RESULTS_PATH}")
    print(
        f"Total elapsed time:    "
        f"{time.perf_counter() - total_start:.2f} seconds"
    )
    print("\nOfficial test set was not used.")


if __name__ == "__main__":
    main()
