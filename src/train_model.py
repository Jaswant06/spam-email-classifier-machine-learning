from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "emails.csv"
MODELS_DIR = BASE_DIR / "models"

SPAM_THRESHOLD = 0.3

MODELS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df["text"]
y = df["spam"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2),
)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}

results = []
trained_pipelines = {}

for model_name, classifier in models.items():
    pipeline = Pipeline(
        steps=[
            ("tfidf", tfidf),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)
    trained_pipelines[model_name] = pipeline

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"\n{model_name} Results")
    print("-" * (len(model_name) + 8))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["Non-Spam", "Spam"]))

    results.append(
        {
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        }
    )

comparison = pd.DataFrame(results)
print("\nModel Comparison")
print("----------------")
print(comparison)

comparison.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

logistic_pipeline = trained_pipelines["Logistic Regression"]

spam_probabilities = logistic_pipeline.predict_proba(X_test)[:, 1]
threshold_predictions = (spam_probabilities >= SPAM_THRESHOLD).astype(int)

threshold_accuracy = accuracy_score(y_test, threshold_predictions)
threshold_precision = precision_score(y_test, threshold_predictions)
threshold_recall = recall_score(y_test, threshold_predictions)
threshold_f1 = f1_score(y_test, threshold_predictions)

print("\nThreshold-Tuned Logistic Regression")
print("-----------------------------------")
print("Threshold:", SPAM_THRESHOLD)
print("Accuracy:", round(threshold_accuracy, 4))
print("Precision:", round(threshold_precision, 4))
print("Recall:", round(threshold_recall, 4))
print("F1 Score:", round(threshold_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, threshold_predictions))

print("\nClassification Report:")
print(classification_report(y_test, threshold_predictions, target_names=["Non-Spam", "Spam"]))

threshold_info = {
    "model_name": "Threshold-Tuned Logistic Regression",
    "spam_threshold": SPAM_THRESHOLD,
    "accuracy": threshold_accuracy,
    "precision": threshold_precision,
    "recall": threshold_recall,
    "f1_score": threshold_f1,
}

joblib.dump(logistic_pipeline, MODELS_DIR / "best_spam_classifier.pkl")
joblib.dump(threshold_info, MODELS_DIR / "threshold_info.pkl")

print("\nBest overall model: Threshold-Tuned Logistic Regression")
print(f"Spam threshold: {SPAM_THRESHOLD}")
print("Saved tuned Logistic Regression model.")
print("Saved threshold information.")

test_emails = [
    "Congratulations! You won a free iPhone. Click here to claim your prize.",
    "Hi, can we reschedule our meeting to tomorrow afternoon?",
    "Urgent! Your account has been compromised. Verify your password now.",
    "Please find attached the notes from today's project discussion and enter your credit card information correctly nothing sus ok??.",
]

print("\nCustom Email Predictions")
print("------------------------")

for email in test_emails:
    probability = logistic_pipeline.predict_proba([email])[0][1]
    label = "Spam" if probability >= SPAM_THRESHOLD else "Non-Spam"

    print("\nEmail:", email)
    print("Prediction:", label)
    print("Spam probability:", round(probability, 4))
