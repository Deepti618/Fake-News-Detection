"""
Fake News Detection System - ML Model
Uses TF-IDF + PassiveAggressiveClassifier trained on real dataset
Dataset: Fake.csv + True.csv  (title, text, subject, date)
"""

import pandas as pd
import numpy as np
import pickle
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline


# ─── Paths ─────────────────────────────────────────────────────────────────────
FAKE_CSV = "Fake.csv"
TRUE_CSV  = "True.csv"
MODEL_PATH = "fake_news_model.pkl"


# ─── Text Preprocessing ────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\(reuters\)", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─── Dataset Loading ───────────────────────────────────────────────────────────

def load_dataset(fake_path: str = FAKE_CSV, true_path: str = TRUE_CSV) -> pd.DataFrame:
    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError(
            f"Dataset files not found: '{fake_path}' and '{true_path}'.\n"
            "Place both CSV files in the same directory as model.py."
        )
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    fake_df["label"] = "FAKE"
    true_df["label"] = "REAL"
    df = pd.concat([fake_df, true_df], ignore_index=True)
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df[["content", "label", "subject", "date"]].copy()
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Dataset: {len(df):,} articles  |  REAL: {(df.label=='REAL').sum():,}  FAKE: {(df.label=='FAKE').sum():,}")
    return df


# ─── Model Training ────────────────────────────────────────────────────────────

def train_model(fake_path: str = FAKE_CSV, true_path: str = TRUE_CSV):
    df = load_dataset(fake_path, true_path)
    df["clean"] = df["content"].apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                                   stop_words="english", sublinear_tf=True)),
        ("clf", PassiveAggressiveClassifier(max_iter=1000, random_state=42, C=1.0)),
    ])
    print(f"  Training on {len(X_train):,} samples...")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["REAL", "FAKE"])
    metrics = {
        "accuracy": round(accuracy * 100, 2),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": cm.tolist(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "total_size": len(df),
    }
    print(f"  Accuracy: {metrics['accuracy']}%")
    return pipeline, metrics


# ─── Prediction ────────────────────────────────────────────────────────────────

def predict(pipeline, text: str) -> dict:
    cleaned = clean_text(text)
    label = pipeline.predict([cleaned])[0]
    score = pipeline.decision_function([cleaned])[0]
    confidence = float(1 / (1 + np.exp(-abs(score))))
    return {
        "label": label,
        "confidence": round(confidence * 100, 1),
        "raw_score": round(float(score), 4),
    }


# ─── Save / Load ───────────────────────────────────────────────────────────────

def save_model(pipeline, path: str = MODEL_PATH):
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"  Model saved → {path}")


def load_model(path: str = MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


# ─── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  FAKE NEWS DETECTION SYSTEM — Model Training")
    print("=" * 60)
    print("\n[1] Training model on real dataset...")
    pipeline, metrics = train_model()
    cm = metrics["confusion_matrix"]
    print(f"\n[2] Results:")
    print(f"    Accuracy  : {metrics['accuracy']}%")
    print(f"    Train     : {metrics['train_size']:,}  |  Test: {metrics['test_size']:,}")
    print(f"    Confusion Matrix:")
    print(f"               Pred REAL   Pred FAKE")
    print(f"    Act REAL   {cm[0][0]:<12}{cm[0][1]}")
    print(f"    Act FAKE   {cm[1][0]:<12}{cm[1][1]}")
    print("\n[3] Saving model...")
    save_model(pipeline)
    print("\n[4] Sample Predictions:")
    samples = [
        "Scientists publish new climate research findings in Nature journal",
        "SHOCKING secret cure doctors don't want you to know eliminates all disease",
        "Federal Reserve raises interest rates amid inflation concerns",
        "EXPOSED deep state conspiracy controls all world governments revealed",
    ]
    for s in samples:
        r = predict(pipeline, s)
        icon = "✅ REAL" if r["label"] == "REAL" else "❌ FAKE"
        print(f"    {icon}  ({r['confidence']}%)  {s[:65]}")
    print("\nDone!\n")
