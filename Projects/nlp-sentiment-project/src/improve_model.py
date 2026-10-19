
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Make the project root importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import load_reviews


def main():
    start = time.perf_counter()

    print("=" * 60)
    print("IMDb SENTIMENT MODEL IMPROVEMENT")
    print("=" * 60)

    # load_reviews() takes only the split name.
    print("\nLoading IMDb training reviews...")
    texts, labels = load_reviews("train")

    print(f"Loaded reviews: {len(texts):,}")

    # Reserve 20% of the official training set for validation.
    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    print(f"Training subset:   {len(X_train):,}")
    print(f"Validation subset: {len(X_val):,}")

    experiments = [
        {"ngram_range": (1, 1), "C": 1.0},
        {"ngram_range": (1, 2), "C": 0.5},
        {"ngram_range": (1, 2), "C": 1.0},
        {"ngram_range": (1, 2), "C": 4.0},
    ]

    best_accuracy = -1.0
    best_config = None
    best_predictions = None
    best_model = None
    results = []

    for number, config in enumerate(experiments, start=1):
        print("\n" + "=" * 60)
        print(f"Experiment {number}/{len(experiments)}")
        print(
            f"ngram_range={config['ngram_range']}, "
            f"C={config['C']}"
        )

        model = Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=config["ngram_range"],
                min_df=2,
                max_df=0.95,
                max_features=100_000,
                sublinear_tf=True,
                dtype=np.float32,
            )),
            ("classifier", LogisticRegression(
                solver="liblinear",
                C=config["C"],
                max_iter=1000,
                random_state=42,
            )),
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        accuracy = accuracy_score(y_val, predictions)

        results.append((config, accuracy))
        print(f"Validation accuracy: {accuracy:.4%}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_config = config
            best_predictions = predictions
            best_model = model

    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)

    for config, accuracy in results:
        print(
            f"ngrams={config['ngram_range']}, "
            f"C={config['C']}: {accuracy:.4%}"
        )

    print("\nBEST CONFIGURATION:", best_config)
    print(f"Best validation accuracy: {best_accuracy:.4%}")

    print("\nClassification report:")
    print(classification_report(
        y_val,
        best_predictions,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        digits=4,
        zero_division=0,
    ))

    # Show ten examples the best model got wrong.
    print("\nMISCLASSIFIED REVIEWS")
    shown = 0

    for review, actual, predicted in zip(
        X_val, y_val, best_predictions
    ):
        if actual != predicted:
            actual_label = "Positive" if actual == 1 else "Negative"
            predicted_label = "Positive" if predicted == 1 else "Negative"

            print("\n" + "-" * 60)
            print("ACTUAL:   ", actual_label)
            print("PREDICTED:", predicted_label)
            print("REVIEW:", review[:500].replace("\n", " "))

            shown += 1
            if shown >= 10:
                break

    print(f"\nDisplayed {shown} misclassified reviews.")
    print(f"Elapsed time: {time.perf_counter() - start:.1f} seconds")

    # This model is the best on validation, not yet the final model.
    print("\nNo model has been overwritten.")
    print("Use validation results to choose the final configuration.")


if __name__ == "__main__":
    main()
