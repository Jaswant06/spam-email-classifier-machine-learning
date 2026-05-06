from pathlib import Path

import joblib


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_spam_classifier.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold_info.pkl"


model = joblib.load(MODEL_PATH)
threshold_info = joblib.load(THRESHOLD_PATH)

spam_threshold = threshold_info["spam_threshold"]

email_text = input("Enter email text: ")

spam_probability = model.predict_proba([email_text])[0][1]
prediction = "Spam" if spam_probability >= spam_threshold else "Non-Spam"

print("\nPrediction Result")
print("-----------------")
print("Prediction:", prediction)
print("Spam probability:", round(spam_probability, 4))
print("Threshold:", spam_threshold)
