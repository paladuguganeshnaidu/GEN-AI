
from pathlib import Path
import re
import json
import time

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(
    r"C:\Users\ganes\Downloads\aclImdb_v1\aclImdb"
)

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "imdb_sentiment_pipeline_v2.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
REPORT_PATH = REPORT_DIR / "classification_report.txt"
CONFUSION_PATH = REPORT_DIR / "confusion_matrix.png"

RANDOM_STATE = 42
MAX_FEATURES = 100_000

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. REVIEW CLEANING
# --------------------------------------------------

def clean_text(text: str) -> str:
    """Remove basic HTML artifacts and normalize whitespace."""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------
# 3. LOAD LABELED REVIEWS FROM .TXT FILES
# --------------------------------------------------

def load_reviews(split: str):
    """
    pos -> 1
    neg -> 0

    Intentionally ignores train/unsup because those
    reviews have no sentiment labels.
    """
    texts = []
    labels = []

    for folder, label in [("neg", 0), ("pos", 1)]:
        review_dir = DATA_DIR / split / folder

        if not review_dir.is_dir():
            raise FileNotFoundError(
                f"Missing directory: {review_dir}"
            )

        files = sorted(review_dir.glob("*.txt"))

        if not files:
            raise RuntimeError(
                f"No .txt reviews found in {review_dir}"
            )

        print(f"Reading {split}/{folder}: {len(files):,} files")

        for file_path in files:
            try:
                text = file_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
                text = clean_text(text)

                if text:
                    texts.append(text)
                    labels.append(label)

            except OSError as exc:
                raise RuntimeError(
                    f"Could not read {file_path}"
                ) from exc

    return texts, np.asarray(labels, dtype=np.int8)


# --------------------------------------------------
# 4. LOAD TRAINING AND OFFICIAL TEST DATA
# --------------------------------------------------

def main():
    print("=" * 65)
    print("IMDb SENTIMENT ANALYSIS - TRAINING PIPELINE")
    print("=" * 65)

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: {DATA_DIR}"
        )

    start = time.perf_counter()

    X_train, y_train = load_reviews("train")
    X_test, y_test = load_reviews("test")

    print("\nDataset loaded successfully.")
    print(f"Training reviews: {len(X_train):,}")
    print(f"Test reviews:     {len(X_test):,}")
    print(f"Training positive: {(y_train == 1).sum():,}")
    print(f"Training negative: {(y_train == 0).sum():,}")
    print(f"Test positive:     {(y_test == 1).sum():,}")
    print(f"Test negative:     {(y_test == 0).sum():,}")

    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain both classes.")

    if len(np.unique(y_test)) != 2:
        raise ValueError("Test data must contain both classes.")

    # --------------------------------------------------
    # 5. BUILD THE NLP MODEL
    # --------------------------------------------------

    print("\nBuilding TF-IDF + Logistic Regression pipeline...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                max_features=MAX_FEATURES,
                min_df=2,
                max_df=0.98,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=4.0,
                solver="liblinear",
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    # --------------------------------------------------
    # 6. TRAIN
    # --------------------------------------------------

    print("\nTraining started...")
    train_start = time.perf_counter()

    model.fit(X_train, y_train)

    train_seconds = time.perf_counter() - train_start

    print(f"Training completed in {train_seconds:.2f} seconds.")

    feature_count = len(
        model.named_steps["tfidf"].vocabulary_
    )
    print(f"Learned TF-IDF features: {feature_count:,}")

    # --------------------------------------------------
    # 7. EVALUATE ON UNSEEN OFFICIAL TEST DATA
    # --------------------------------------------------

    print("\nEvaluating on the official test set...")

    y_pred = model.predict(X_test)
    y_score = model.decision_function(X_test)

    metrics = {
        "dataset": "IMDb Large Movie Review Dataset",
        "model": "TF-IDF + Logistic Regression",
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "tfidf_features": int(feature_count),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "training_seconds": float(train_seconds),
    }

    print("\n" + "=" * 65)
    print("FINAL TEST METRICS")
    print("=" * 65)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name:22s}: {value:.4f}")
        else:
            print(f"{name:22s}: {value}")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        digits=4,
        zero_division=0,
    )

    print("\nClassification report:")
    print(report)

    # --------------------------------------------------
    # 8. SAVE EVALUATION ARTIFACTS
    # --------------------------------------------------

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    REPORT_PATH.write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"],
    )
    display.plot(values_format="d")
    plt.title("IMDb Sentiment - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_PATH, dpi=150)
    plt.close()

    # --------------------------------------------------
    # 9. SAVE THE COMPLETE TRAINED PIPELINE
    # --------------------------------------------------

    print("\nSaving trained pipeline...")

    joblib.dump(model, MODEL_PATH, compress=3)

    total_seconds = time.perf_counter() - start

    print(f"\nModel saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")
    print(f"Report saved: {REPORT_PATH}")
    print(f"Confusion matrix saved: {CONFUSION_PATH}")
    print(f"Total elapsed time: {total_seconds:.2f} seconds")

    print("\nTraining pipeline finished successfully.")


if __name__ == "__main__":
    main()
