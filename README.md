# Spam Email Classifier Using Machine Learning

## Project Goal

This project builds a machine learning model that classifies emails as spam or non-spam using text data.

The project covers a practical classification workflow:

- exploratory data analysis
- text feature extraction with TF-IDF
- model training
- model comparison
- precision, recall, and F1-score evaluation
- threshold tuning
- saving and reusing the trained model for new email predictions

## Dataset

The dataset is stored in:

- `data/emails.csv`

Dataset size:

- 5,728 emails
- 2 columns

Columns:

- `text`: email content
- `spam`: target label

Label meaning:

```text
0 = Non-Spam
1 = Spam
```

## Tools Used

- Python
- pandas
- matplotlib
- seaborn
- scikit-learn
- joblib

## Exploratory Data Analysis

The EDA showed:

- total emails: 5,728
- non-spam emails: 4,360
- spam emails: 1,368
- non-spam percentage: 76.1%
- spam percentage: 23.9%

The dataset is imbalanced, so accuracy alone is not enough to evaluate the model. Precision, recall, F1-score, and the confusion matrix are more useful for understanding spam detection performance.

EDA plots are saved in the `plots/` folder:

- `class_distribution.png`
- `text_length_distribution.png`
- `word_count_distribution.png`

## Text Vectorization

Machine learning models cannot directly understand raw text, so email text was converted into numeric features using TF-IDF.

The project uses:

```python
TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)
```

This allows the model to learn from both individual words and two-word phrases.

## Models Trained

Two classification models were trained and compared:

- Multinomial Naive Bayes
- Logistic Regression

Both models were evaluated using:

- accuracy
- precision
- recall
- F1-score
- confusion matrix

## Default Model Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Naive Bayes | 0.9825 | 0.9811 | 0.9453 | 0.9628 |
| Logistic Regression | 0.9825 | 0.9847 | 0.9416 | 0.9627 |

Both default models performed well, but their spam recall could still be improved.

## Threshold Tuning

The Logistic Regression model outputs spam probabilities. Instead of using the default `0.5` classification threshold, this project uses a custom threshold:

```text
Spam threshold = 0.3
```

This makes the model more aggressive about catching spam.

## Tuned Model Results

Best overall model:

- Threshold-Tuned Logistic Regression

Final metrics:

| Metric | Score |
|---|---:|
| Accuracy | 0.9860 |
| Precision | 0.9479 |
| Recall | 0.9964 |
| F1 Score | 0.9715 |

## Confusion Matrix

```text
[[857  15]
 [  1 273]]
```

Rows represent actual labels. Columns represent predicted labels.

Interpretation:

- 857 non-spam emails were correctly predicted as non-spam.
- 15 non-spam emails were incorrectly marked as spam.
- 1 spam email was missed.
- 273 spam emails were correctly caught.

Threshold tuning improved spam recall and reduced missed spam emails to only 1 in the test set, while accepting a small increase in false positives.

## Custom Email Prediction

The project includes:

- `src/predict_email.py`

This script loads the trained model and threshold information, then predicts whether a new email is spam or non-spam.

Example usage:

```bash
python src/predict_email.py
```

Example output:

```text
Prediction: Spam
Spam probability: 0.723
Threshold: 0.3
```

## Saved Outputs

The training script saves:

- `models/model_comparison.csv`
- `models/best_spam_classifier.pkl`
- `models/threshold_info.pkl`

The `.pkl` files are generated locally when `src/train_model.py` runs. They are ignored by Git to avoid committing binary model artifacts.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run EDA:

```bash
python src/eda.py
```

Train and evaluate models:

```bash
python src/train_model.py
```

Predict a custom email:

```bash
python src/predict_email.py
```

## Project Structure

```text
spam-email-classifier-machine-learning/
+-- data/
|   +-- emails.csv
+-- models/
|   +-- model_comparison.csv
+-- plots/
|   +-- class_distribution.png
|   +-- text_length_distribution.png
|   +-- word_count_distribution.png
+-- src/
|   +-- eda.py
|   +-- train_model.py
|   +-- predict_email.py
+-- .gitignore
+-- README.md
+-- requirements.txt
```

## What I Learned

- How to work with text data for machine learning
- How to convert raw text into TF-IDF features
- How to train Naive Bayes and Logistic Regression classifiers
- Why accuracy is not enough for imbalanced classification problems
- How precision, recall, and F1-score explain model behavior
- How threshold tuning changes the tradeoff between false positives and false negatives
- How to save a trained model and reuse it for new predictions
