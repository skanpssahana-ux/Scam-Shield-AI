import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = os.path.join("data", "spam.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Load UCI SMS Spam Collection dataset
df = pd.read_csv(DATA_PATH, encoding="latin-1")[["v1", "v2"]].dropna()
df.columns = ["label", "text"]
df["target"] = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000)),
])

pipeline.fit(X_train, y_train)
preds = pipeline.predict(X_test)
print(f"Validation Accuracy: {accuracy_score(y_test, preds):.2%}")

joblib.dump(pipeline, os.path.join(MODEL_DIR, "scam_text_model.pkl"))
print("Saved models/scam_text_model.pkl")
