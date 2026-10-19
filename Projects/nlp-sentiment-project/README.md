# IMDb Sentiment Analysis Using Machine Learning

A complete NLP project that classifies movie reviews as **Positive** or **Negative** using TF-IDF feature extraction and machine learning algorithms. The project includes model training, evaluation, error analysis, and a comparison of four classification algorithms.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Technology Stack](#technology-stack)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Baseline Model Results](#baseline-model-results)
- [Four-Model Comparison](#four-model-comparison)
- [Understanding the Results](#understanding-the-results)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Project](#running-the-project)
- [Model Improvement Strategy](#model-improvement-strategy)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)

---

## Project Overview

Sentiment analysis is an NLP task that identifies the emotional polarity expressed in text. In this project, a machine learning model learns to classify movie reviews according to whether their sentiment is positive or negative.

The project uses the IMDb Large Movie Review Dataset, which contains 50,000 labeled movie reviews split into 25,000 training reviews and 25,000 official test reviews.

The primary model uses TF-IDF to convert textual reviews into numerical feature vectors and Logistic Regression to learn the relationship between those features and sentiment labels.

A separate experiment compares four algorithms using the same training/validation split:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Random Forest
4. Linear Support Vector Machine (Linear SVM)

The main model achieved **90.57% accuracy** on the official test set. The four-model experiment is a separate validation experiment using a smaller TF-IDF vocabulary.

## Objectives

- Build an end-to-end NLP classification pipeline.
- Load and process labeled movie reviews.
- Convert text into numerical representations using TF-IDF.
- Train a supervised sentiment classifier.
- Evaluate classification performance using multiple metrics.
- Inspect misclassified reviews to understand model weaknesses.
- Compare different machine learning algorithms.
- Save the trained model and evaluation artifacts.
- Establish a reproducible workflow for future experimentation.

## Dataset

**Dataset:** IMDb Large Movie Review Dataset

**Source:** Stanford AI Lab

Dataset information: https://ai.stanford.edu/~amaas/data/sentiment/

| Property | Details |
|---|---|
| Total labeled reviews | 50,000 |
| Training reviews | 25,000 |
| Official test reviews | 25,000 |
| Negative reviews | 25,000 |
| Positive reviews | 25,000 |
| Task | Binary sentiment classification |
| Label `0` | Negative |
| Label `1` | Positive |

### Dataset organization

The extracted dataset contains labeled reviews organized into separate folders:

```text
aclImdb/
├── train/
│   ├── neg/
│   ├── pos/
│   └── unsup/
└── test/
    ├── neg/
    └── pos/
```

The supervised training pipeline reads the `neg` and `pos` folders. The unlabeled `unsup` reviews are not used for supervised classification.

### Data preprocessing

The training script applies basic text cleaning:

- Removes HTML line-break tags.
- Removes remaining HTML tags.
- Normalizes repeated whitespace.
- Strips leading and trailing whitespace.
- Reads files using UTF-8 with replacement for invalid characters.

TF-IDF performs additional text normalization and feature extraction according to its configuration.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| scikit-learn | Machine learning and evaluation |
| NumPy | Numerical operations and label arrays |
| Joblib | Saving and loading trained pipelines |
| Matplotlib | Confusion matrix visualization |
| JSON | Structured metrics storage |
| PowerShell | Windows development environment |

## Project Workflow

```text
IMDb Dataset
     ↓
Load Labeled Reviews
     ↓
Clean Text
     ↓
Split Training and Validation Data
     ↓
TF-IDF Feature Extraction
     ↓
Train Machine Learning Models
     ↓
Evaluate Predictions
     ↓
Analyze Misclassified Reviews
     ↓
Compare Model Performance
     ↓
Select a Candidate Model
     ↓
Final Test Evaluation
     ↓
Save Model and Reports
     ↓
Prediction on New Reviews
```

The main training script uses the official train/test split. The four-model experiment creates a separate validation split from the official training data and does not use the official test set.

## Model Architecture

### 1. Text preprocessing

Raw reviews are cleaned before feature extraction.

For example:

```text
Input:
"This movie was <br /> absolutely brilliant!"

After cleaning:
"This movie was absolutely brilliant!"
```

The cleaned text is passed to the feature extraction stage.

### 2. TF-IDF feature extraction

TF-IDF converts textual data into numerical features that machine learning algorithms can process.

The main model uses:

```python
TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    max_features=100_000,
    min_df=2,
    max_df=0.98,
    sublinear_tf=True,
    dtype=np.float32,
)
```

Key parameters:

- `ngram_range=(1, 2)`: Uses individual words and consecutive two-word phrases.
- `max_features=100_000`: Limits the vocabulary to at most 100,000 features.
- `min_df=2`: Ignores features appearing in fewer than two documents.
- `max_df=0.98`: Ignores features appearing in more than 98% of documents.
- `sublinear_tf=True`: Applies sublinear term-frequency scaling.
- `dtype=np.float32`: Uses 32-bit floating-point feature values.

Using both unigrams and bigrams allows the model to represent phrases such as "not good" instead of relying only on individual words.

### 3. Logistic Regression

The primary classifier is Logistic Regression:

```python
LogisticRegression(
    C=4.0,
    solver="liblinear",
    max_iter=1000,
    random_state=42,
)
```

Logistic Regression learns feature weights that help distinguish positive and negative reviews.

The parameter `C` controls regularization strength inversely: a larger value means weaker regularization. The selected value of `4.0` was used in the main training configuration and the model-comparison experiment.

### 4. Complete pipeline

TF-IDF and Logistic Regression are combined in a scikit-learn `Pipeline`. This keeps feature extraction and prediction together and allows the saved artifact to process new text consistently.

## Training Configuration

The main model uses:

| Parameter | Value |
|---|---|
| Training samples | 25,000 |
| Official test samples | 25,000 |
| Maximum TF-IDF features | 100,000 |
| N-gram range | `(1, 2)` |
| Minimum document frequency | 2 |
| Maximum document frequency | 0.98 |
| Classifier | Logistic Regression |
| Regularization parameter `C` | 4.0 |
| Solver | `liblinear` |
| Maximum iterations | 1,000 |
| Random state | 42 |

The main script fits the TF-IDF vocabulary on the training reviews and then transforms the official test reviews using that fitted vocabulary.

## Baseline Model Results

The following metrics were obtained from the main training pipeline's official test evaluation.

| Metric | Result |
|---|---:|
| Accuracy | 90.57% |
| Precision | 90.45% |
| Recall | 90.72% |
| F1-score | 90.59% |
| ROC-AUC | 0.9664 |
| Training time reported | 53.48 seconds |
| Learned TF-IDF features | 100,000 |

The training time above is the time reported by the script for `model.fit()`. The overall pipeline run reported approximately 1,405 seconds, including data loading, evaluation, and artifact generation.

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 90.69% | 90.42% | 90.56% | 12,500 |
| Positive | 90.45% | 90.72% | 90.59% | 12,500 |
| **Overall accuracy** | | | **90.57%** | **25,000** |

### Interpretation

- **Accuracy:** The model correctly classified approximately 90.57% of the official test reviews.
- **Precision:** Measures how often predictions for a particular sentiment are correct.
- **Recall:** Measures how many actual examples of a sentiment the model identifies.
- **F1-score:** Combines precision and recall into a single metric.
- **ROC-AUC:** Measures how well the model's decision scores distinguish between the two classes across possible thresholds.

The similar precision, recall, and F1-scores for both classes indicate balanced performance on positive and negative reviews.

## Four-Model Comparison

A separate experiment compared four classifiers on the same validation split.

### Experimental setup

| Property | Value |
|---|---|
| Source data | Official IMDb training split |
| Training subset | 20,000 reviews |
| Validation subset | 5,000 reviews |
| Validation split | 80% / 20% |
| Random state | 42 |
| TF-IDF maximum features | 30,000 |
| N-gram range | `(1, 2)` |
| Vocabulary fitting | Training subset only |
| Official test set used | No |

All four models used the same TF-IDF feature matrix. This isolates the classifier comparison under a shared representation.

### Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 89.46% | 88.76% | 90.36% | **89.55%** | **0.9608** |
| Linear SVM | **89.48%** | **88.95%** | 90.16% | 89.55% | 0.9596 |
| Multinomial Naive Bayes | 86.94% | 86.95% | 86.92% | 86.94% | 0.9433 |
| Random Forest | 83.18% | 81.08% | **86.56%** | 83.73% | 0.9142 |

### Training times

| Model | Reported training time |
|---|---:|
| Multinomial Naive Bayes | 0.08 seconds |
| Logistic Regression | 1.33 seconds |
| Random Forest | 10.41 seconds |
| Linear SVM | 0.93 seconds |

These timings cover classifier fitting after TF-IDF feature extraction, not total experiment runtime.

### Model descriptions

**Multinomial Naive Bayes**

A probabilistic baseline commonly used for text classification. It trains very quickly but achieved lower validation performance than the two leading linear classifiers.

**Logistic Regression**

A linear classifier that learns feature weights and produces probability estimates. It achieved the highest validation F1-score by a small margin and the highest ROC-AUC in this experiment.

**Random Forest**

An ensemble classifier that combines decision trees. Under the tested configuration, it achieved the lowest validation accuracy and F1-score. This result applies to this configuration, not every possible Random Forest setup.

**Linear SVM**

A linear Support Vector Machine that learns a separating boundary with a maximum-margin objective. It achieved the highest validation accuracy and was slightly faster than Logistic Regression in this run.

### Interpretation of the comparison

Logistic Regression and Linear SVM performed almost identically. Their validation F1-scores differed by less than 0.01 percentage points.

The leading model depends on the metric:

- Highest validation accuracy: Linear SVM.
- Highest validation F1-score: Logistic Regression, by a very small margin.
- Highest validation ROC-AUC: Logistic Regression.
- Fastest classifier fitting: Multinomial Naive Bayes.

Logistic Regression is the leading candidate when considering F1-score and ROC-AUC together, while Linear SVM remains a strong alternative.

**Important:** These validation results cannot be compared directly with the main model's 90.57% official test accuracy. The main model used up to 100,000 TF-IDF features, whereas the four-model experiment used 30,000 features and a different data split.

The experiment does not establish that one of these classifiers is definitively better on the official test set.

## Project Structure

```text
nlp-sentiment-project/
├── src/
│   ├── train.py
│   ├── improve_model.py
│   └── compare_models.py
├── models/
│   ├── imdb_sentiment_pipeline.joblib
│   └── imdb_sentiment_pipeline_v2.joblib
├── reports/
│   ├── metrics.json
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── model_comparison.json
├── requirements.txt
├── .gitignore
└── README.md
```

The model filenames listed above reflect the intended artifacts; retain only those files that actually exist in your project directory. The original baseline should be preserved when evaluating a new model version.

## Installation and Setup

### Requirements

- Python 3.10 or a compatible version supported by your installed dependencies.
- Windows, macOS, or Linux.
- The extracted IMDb dataset.
- Sufficient RAM and disk space for TF-IDF feature matrices and model artifacts.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd nlp-sentiment-project
```

Replace `<YOUR_REPOSITORY_URL>` with the actual repository URL.

### 2. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, a process-scoped execution policy can be used for the current terminal session.

### 3. Install dependencies

Create a `requirements.txt` containing:

```text
scikit-learn
numpy
joblib
matplotlib
```

Then install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

For reproducible research, record the exact versions used after confirming the environment:

```powershell
python -m pip freeze
```

### 4. Configure the dataset path

The training script currently uses a local Windows path:

```python
DATA_DIR = Path(
    r"C:\Users\ganes\Downloads\aclImdb_v1\aclImdb"
)
```

Update this setting if the dataset is stored elsewhere. The directory should contain the `train` and `test` folders, each with `neg` and `pos` subfolders.

## Running the Project

Run commands from the project root.

### Train and evaluate the main model

```powershell
python -m src.train
```

This command:

1. Loads the labeled training and official test reviews.
2. Cleans the text.
3. Fits TF-IDF on the training data.
4. Trains Logistic Regression.
5. Calculates official test metrics.
6. Saves the trained pipeline and reports.

### Run the hyperparameter experiment

```powershell
python -m src.improve_model
```

This experiment compares different TF-IDF n-gram and Logistic Regression regularization settings using a validation split from the training data.

### Run the four-model comparison

```powershell
python -m src.compare_models
```

This compares Multinomial Naive Bayes, Logistic Regression, Random Forest, and Linear SVM and saves validation results to `reports/model_comparison.json`.

## Saved Artifacts

The training pipeline produces the following artifacts:

| Artifact | Purpose |
|---|---|
| `imdb_sentiment_pipeline_v2.joblib` | Serialized TF-IDF and Logistic Regression pipeline, if saved under that filename |
| `metrics.json` | Structured overall test metrics |
| `classification_report.txt` | Per-class precision, recall, and F1-score |
| `confusion_matrix.png` | Visualization of classification errors |
| `model_comparison.json` | Results of the four-model validation experiment |

The model is saved using Joblib. Load serialized models only from trusted sources because loading a malicious serialized artifact can execute code.

## Model Improvement Strategy

The current project has implemented an initial hyperparameter comparison and error inspection. Further improvements should be conducted using validation data.

### 1. Error analysis

Inspect misclassified reviews to identify:

- Sarcasm and irony.
- Mixed positive and negative opinions.
- Negation and phrase-level sentiment.
- Uncommon vocabulary and misspellings.
- Reviews whose overall sentiment is difficult to infer from isolated words.

### 2. Feature engineering

Possible experiments include:

- Increasing the TF-IDF vocabulary to 100,000 features for the four-model comparison.
- Comparing unigrams against unigrams plus bigrams.
- Testing word-level versus character-level n-grams.
- Testing different `min_df` and `max_df` settings.

### 3. Hyperparameter tuning

Tune Logistic Regression's `C` and Linear SVM's `C` using a validation set or cross-validation. Select the final configuration based on the metric that best matches the project's objective.

### 4. Fair final evaluation

After selecting a model using validation results:

1. Train the selected configuration on the full official training split.
2. Evaluate it on the official test split.
3. Compare it against the original baseline.
4. Record the configuration, metrics, and training time.

The official test set should not be repeatedly used to choose model settings.

## Limitations

- The model performs binary sentiment classification only.
- TF-IDF represents text through token-based features and does not deeply understand context.
- Sarcasm, irony, mixed sentiment, and complex language can cause errors.
- The four-model comparison uses a reduced vocabulary of 30,000 features.
- Random Forest performance may vary with different parameters and feature representations.
- The current experiments do not establish performance on domains outside IMDb movie reviews.
- The current project results do not include a measured production deployment or live-user evaluation.

## Future Improvements

- Compare Logistic Regression and Linear SVM using the same 100,000-feature validation setup.
- Add cross-validation and systematic hyperparameter tuning.
- Generate automated error-analysis reports.
- Add a command-line prediction interface.
- Develop a Flask or FastAPI interface for interactive sentiment prediction.
- Track model versions and evaluation results.
- Experiment with neural-network and transformer-based sentiment models.
- Evaluate generalization on reviews from other sources.

## Conclusion

This project demonstrates a complete classical NLP workflow, from loading and cleaning text to feature extraction, model training, evaluation, and experimentation.

The primary TF-IDF + Logistic Regression pipeline achieved **90.57% official test accuracy**, with a ROC-AUC of **0.9664**. In a separate four-model validation experiment, Logistic Regression and Linear SVM achieved nearly identical F1-scores of approximately **89.55%**.

The results demonstrate that classical machine learning can provide strong sentiment-classification performance while remaining relatively lightweight. Further comparisons should use a consistent validation setup and reserve the official test set for final evaluation.

---

**Project:** IMDb Sentiment Analysis  
**Task:** Binary sentiment classification  
**Primary algorithm:** Logistic Regression  
**Text representation:** TF-IDF  
**Baseline official test accuracy:** 90.57%
