from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "emails.csv"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
print("First 5 rows:")
print(df.head())

print("\n Dataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["spam"].value_counts())

print("\nClass distribution percentage:")
print(df["spam"].value_counts(normalize=True) * 100)

df["text_length"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().str.len()

print("\nText length stats:")
print(df.groupby("spam")["text_length"].describe())

print("\nWord count stats:")
print(df.groupby("spam")["word_count"].describe())

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="spam")
plt.title("Spam vs Non-Spam Email Count")
plt.xlabel("Label: 0 = Non-Spam, 1 = Spam")
plt.ylabel("Count")
plt.savefig(PLOTS_DIR / "class_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="text_length", hue="spam", bins=50, alpha=0.6)
plt.title("Email Text Length Distribution")
plt.xlabel("Text Length")
plt.ylabel("Count")
plt.savefig(PLOTS_DIR / "text_length_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="word_count", hue="spam", bins=50, alpha=0.6)
plt.title("Email Word Count Distribution")
plt.xlabel("Word Count")
plt.ylabel("Count")
plt.savefig(PLOTS_DIR / "word_count_distribution.png", bbox_inches="tight")
plt.close()

print("\nEDA plots saved in the plots/ folder.")