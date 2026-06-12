import os
import json
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    FAKE_NEWS_PATH,
    REAL_NEWS_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
)
from src.text_processing import clean_text, count_words


TEXT_COLUMN = "clean_text"


def create_directories():
    """Create project output folders."""
    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def remove_news_artifacts(text):
    """
    Remove common dataset/source artifacts that can make the task unrealistically easy.

    The Fake/Real News Kaggle dataset can contain source-specific patterns.
    If the model learns those shortcuts, evaluation becomes inflated.
    """

    text = str(text)

    # Remove Reuters-style datelines such as:
    # WASHINGTON (Reuters) -
    text = re.sub(r"^[A-Z\s]+\(Reuters\)\s*-", " ", text)

    # Remove Reuters mentions anywhere.
    text = re.sub(r"\bReuters\b", " ", text, flags=re.IGNORECASE)

    # Remove common news agency/source tokens.
    source_terms = [
        "associated press",
        "ap news",
        "washington reuters",
        "new york reuters",
        "london reuters",
    ]

    for term in source_terms:
        text = re.sub(term, " ", text, flags=re.IGNORECASE)

    # Remove month names, because dates/source formatting can leak dataset patterns.
    months = (
        "january|february|march|april|may|june|july|august|"
        "september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec"
    )
    text = re.sub(rf"\b({months})\b", " ", text, flags=re.IGNORECASE)

    return text


def load_dataset():
    """
    Load fake and real news datasets.

    Important changes:
    - Uses article body text only, not title + text.
    - Removes source artifacts.
    - Removes duplicate articles.
    - Removes very short articles.
    """

    if not os.path.exists(FAKE_NEWS_PATH):
        raise FileNotFoundError(f"Missing file: {FAKE_NEWS_PATH}")

    if not os.path.exists(REAL_NEWS_PATH):
        raise FileNotFoundError(f"Missing file: {REAL_NEWS_PATH}")

    fake_df = pd.read_csv(FAKE_NEWS_PATH)
    real_df = pd.read_csv(REAL_NEWS_PATH)

    fake_df[TARGET_COLUMN] = 0
    real_df[TARGET_COLUMN] = 1

    df = pd.concat([fake_df, real_df], axis=0, ignore_index=True)

    required_columns = ["text", TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    original_rows = len(df)

    df = df.dropna(subset=["text", TARGET_COLUMN])

    # Use article body only. Titles can contain very strong dataset-specific clues.
    df["raw_text"] = df["text"].astype(str)

    df["raw_text"] = df["raw_text"].apply(remove_news_artifacts)

    df[TEXT_COLUMN] = df["raw_text"].apply(clean_text)

    df["article_length"] = df[TEXT_COLUMN].apply(count_words)

    # Remove extremely short articles.
    df = df[df["article_length"] > 50]

    before_duplicates = len(df)

    # Remove duplicate cleaned articles.
    df = df.drop_duplicates(subset=[TEXT_COLUMN])

    after_duplicates = len(df)

    # Shuffle dataset.
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    cleaning_report = {
        "original_rows": int(original_rows),
        "rows_after_null_and_short_article_removal": int(before_duplicates),
        "rows_after_duplicate_removal": int(after_duplicates),
        "duplicates_removed": int(before_duplicates - after_duplicates),
        "fake_articles": int((df[TARGET_COLUMN] == 0).sum()),
        "real_articles": int((df[TARGET_COLUMN] == 1).sum()),
        "note": (
            "This training script removes source artifacts and duplicates to reduce "
            "inflated performance caused by dataset shortcuts."
        ),
    }

    with open(f"{REPORTS_DIR}/data_cleaning_report.json", "w") as file:
        json.dump(cleaning_report, file, indent=4)

    return df


def plot_class_distribution(df):
    """Save fake vs real news class distribution."""
    plot_df = df.copy()
    plot_df["label_name"] = plot_df[TARGET_COLUMN].map(
        {
            0: "Fake News",
            1: "Real News",
        }
    )

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=plot_df,
        x="label_name",
        hue="label_name",
        palette="viridis",
        legend=False,
    )

    plt.title("Fake vs Real News Distribution")
    plt.xlabel("News Type")
    plt.ylabel("Number of Articles")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/class_distribution.png")
    plt.close()


def plot_article_length_distribution(df):
    """Save article length distribution by class."""
    plot_df = df.copy()
    plot_df["label_name"] = plot_df[TARGET_COLUMN].map(
        {
            0: "Fake News",
            1: "Real News",
        }
    )

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=plot_df,
        x="article_length",
        hue="label_name",
        bins=60,
        kde=True,
        palette="mako",
    )

    plt.xlim(0, 3000)
    plt.title("Article Length Distribution")
    plt.xlabel("Word Count")
    plt.ylabel("Number of Articles")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/article_length_distribution.png")
    plt.close()


def get_top_words(text_series, top_n=20):
    """Return most common meaningful words from a text series."""
    stop_words = set(ENGLISH_STOP_WORDS)

    extra_stop_words = {
        "said",
        "says",
        "will",
        "would",
        "could",
        "also",
        "one",
        "new",
        "people",
        "time",
        "state",
        "president",
        "government",
    }

    stop_words = stop_words.union(extra_stop_words)

    all_words = []

    for text in text_series:
        words = str(text).split()
        words = [
            word for word in words
            if word not in stop_words and len(word) > 3
        ]
        all_words.extend(words)

    word_counts = Counter(all_words)

    return word_counts.most_common(top_n)


def plot_top_words(df, label_value, filename, title):
    """Save top words for fake or real articles."""
    subset = df[df[TARGET_COLUMN] == label_value]

    top_words = get_top_words(subset[TEXT_COLUMN], top_n=20)

    words = [item[0] for item in top_words]
    counts = [item[1] for item in top_words]

    plt.figure(figsize=(9, 7))

    sns.barplot(
        x=counts,
        y=words,
        hue=words,
        palette="rocket",
        legend=False,
    )

    plt.title(title)
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/{filename}")
    plt.close()


def build_pipeline(model):
    """
    Build text classification pipeline.

    TF-IDF is intentionally limited compared to the previous version.
    This reduces memorization and makes evaluation more realistic.
    """

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.85,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", model),
        ]
    )

    return pipeline


def evaluate_model(model, X_test, y_test):
    """Evaluate model and return metrics, predictions, and probabilities."""
    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    return metrics, y_pred, y_prob


def plot_confusion_matrix_graph(y_test, y_pred):
    """Save confusion matrix graph."""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake News", "Real News"],
        yticklabels=["Fake News", "Real News"],
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/confusion_matrix.png")
    plt.close()


def plot_roc_curve_graph(y_test, y_prob):
    """Save ROC curve graph."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(7, 5))

    plt.plot(fpr, tpr, label=f"ROC AUC = {auc_score:.4f}", color="royalblue")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/roc_curve.png")
    plt.close()


def plot_precision_recall_curve_graph(y_test, y_prob):
    """Save precision-recall curve graph."""
    precision, recall, _ = precision_recall_curve(y_test, y_prob)

    plt.figure(figsize=(7, 5))

    plt.plot(recall, precision, color="purple")

    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/precision_recall_curve.png")
    plt.close()


def plot_model_comparison(comparison_df):
    """Save model comparison chart."""
    metric_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

    plot_df = comparison_df.melt(
        id_vars="model",
        value_vars=metric_columns,
        var_name="metric",
        value_name="score",
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=plot_df,
        x="model",
        y="score",
        hue="metric",
        palette="viridis",
    )

    plt.title("Model Comparison After Leakage Reduction")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/model_comparison.png")
    plt.close()


def save_json_report(report):
    """Save final metrics report."""
    with open(f"{REPORTS_DIR}/metrics.json", "w") as file:
        json.dump(report, file, indent=4)


def train_model():
    """Train fake news detection models and save best model."""
    create_directories()

    print("Loading dataset...")
    df = load_dataset()

    print("Creating exploratory visualizations...")
    plot_class_distribution(df)
    plot_article_length_distribution(df)
    plot_top_words(df, 0, "top_fake_words.png", "Top Words in Fake News")
    plot_top_words(df, 1, "top_real_words.png", "Top Words in Real News")

    X = df[TEXT_COLUMN]
    y = df[TARGET_COLUMN]

    # Larger test size creates a more conservative evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidate_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.7,
            random_state=RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                C=0.5,
                random_state=RANDOM_STATE,
            ),
            cv=3,
        ),
    }

    comparison_results = []
    trained_models = {}

    for model_name, estimator in candidate_models.items():
        print(f"\nTraining {model_name}...")

        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        metrics, _, _ = evaluate_model(pipeline, X_test, y_test)

        comparison_results.append(
            {
                "model": model_name,
                **metrics,
            }
        )

        trained_models[model_name] = pipeline

        print(f"{model_name} Accuracy: {metrics['accuracy']:.4f}")
        print(f"{model_name} ROC-AUC: {metrics['roc_auc']:.4f}")

    comparison_df = pd.DataFrame(comparison_results)
    comparison_df.to_csv(f"{REPORTS_DIR}/model_comparison.csv", index=False)

    best_model_name = comparison_df.sort_values(
        by="roc_auc",
        ascending=False,
    ).iloc[0]["model"]

    best_model = trained_models[best_model_name]

    print(f"\nBest model selected: {best_model_name}")

    best_metrics, y_pred, y_prob = evaluate_model(best_model, X_test, y_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fake News", "Real News"]))

    final_report = {
        "best_model": best_model_name,
        "evaluation_note": (
            "Metrics are calculated after duplicate removal, source artifact removal, "
            "and reduced TF-IDF feature capacity to reduce inflated dataset leakage."
        ),
        **best_metrics,
    }

    save_json_report(final_report)

    print("Saving evaluation visualizations...")
    plot_confusion_matrix_graph(y_test, y_pred)
    plot_roc_curve_graph(y_test, y_prob)
    plot_precision_recall_curve_graph(y_test, y_prob)
    plot_model_comparison(comparison_df)

    joblib.dump(best_model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {REPORTS_DIR}/metrics.json")
    print(f"Data cleaning report saved to: {REPORTS_DIR}/data_cleaning_report.json")
    print(f"Model comparison saved to: {REPORTS_DIR}/model_comparison.csv")
    print(f"Visualizations saved inside: {VISUALIZATIONS_DIR}/")


if __name__ == "__main__":
    train_model()