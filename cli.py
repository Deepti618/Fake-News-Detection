"""
Fake News Detection System - Interactive CLI
Run: python cli.py
"""

import os
import sys
from model import train_model, predict, save_model, load_model, generate_synthetic_dataset

MODEL_PATH = "fake_news_model.pkl"

BANNER = r"""
╔══════════════════════════════════════════════════════╗
║       FAKE NEWS DETECTION SYSTEM                     ║
║                                                      ║
╚══════════════════════════════════════════════════════╝
"""

MENU = """
  [1]  Detect single news article
  [2]  Batch detect (multiple headlines)
  [3]  View model accuracy metrics
  [4]  Retrain model
  [5]  Exit
"""


def load_or_train():
    if os.path.exists(MODEL_PATH):
        print(f"  ✔ Model loaded from '{MODEL_PATH}'")
        return load_model(MODEL_PATH), {}
    print("  ⚙ No saved model found. Training now...")
    pipeline, metrics = train_model()
    save_model(pipeline, MODEL_PATH)
    print(f"  ✔ Model trained. Accuracy: {metrics['accuracy']}%")
    return pipeline, metrics


def format_result(result: dict):
    label = result["label"]
    conf = result["confidence"]
    icon = "✅  REAL NEWS" if label == "REAL" else "❌  FAKE NEWS"
    bar_len = int(conf / 5)
    bar = "█" * bar_len + "░" * (20 - bar_len)
    print(f"\n  ┌─ VERDICT ────────────────────────────────┐")
    print(f"  │  {icon:<40}  │")
    print(f"  │  Confidence: [{bar}] {conf}%  │")
    print(f"  └───────────────────────────────────────────┘")


def detect_single(pipeline):
    print("\n  Paste or type the news headline / article excerpt.")
    print("  (Press Enter twice when done)\n")
    lines = []
    try:
        while True:
            line = input("  > ")
            if line == "" and lines:
                break
            lines.append(line)
    except KeyboardInterrupt:
        return
    text = " ".join(lines).strip()
    if not text:
        print("  [!] No input provided.")
        return
    result = predict(pipeline, text)
    format_result(result)


def detect_batch(pipeline):
    print("\n  Enter headlines one per line. Type 'DONE' to finish.\n")
    headlines = []
    try:
        while True:
            line = input(f"  [{len(headlines)+1}] ").strip()
            if line.upper() == "DONE":
                break
            if line:
                headlines.append(line)
    except KeyboardInterrupt:
        return

    if not headlines:
        print("  [!] No headlines entered.")
        return

    print(f"\n  {'#':<4} {'VERDICT':<14} {'CONF':<8} HEADLINE")
    print("  " + "─" * 70)
    for i, h in enumerate(headlines, 1):
        r = predict(pipeline, h)
        icon = "✅ REAL" if r["label"] == "REAL" else "❌ FAKE"
        print(f"  {i:<4} {icon:<14} {r['confidence']}%{'':<4} {h[:55]}")


def show_metrics(pipeline):
    print("\n  ⚙  Computing metrics on synthetic dataset...")
    _, metrics = train_model(generate_synthetic_dataset())
    print(f"\n  Model Performance")
    print(f"  ─────────────────")
    print(f"  Algorithm   : PassiveAggressiveClassifier + TF-IDF")
    print(f"  Accuracy    : {metrics['accuracy']}%")
    print(f"  Train size  : {metrics['train_size']} samples")
    print(f"  Test size   : {metrics['test_size']} samples")
    cm = metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix (REAL / FAKE)")
    print(f"             Pred REAL   Pred FAKE")
    print(f"  Act REAL     {cm[0][0]:<10}  {cm[0][1]}")
    print(f"  Act FAKE     {cm[1][0]:<10}  {cm[1][1]}")


def retrain(pipeline_ref):
    print("\n  ⚙  Retraining model on synthetic dataset...")
    p, m = train_model()
    save_model(p, MODEL_PATH)
    print(f"  ✔ Retrained. Accuracy: {m['accuracy']}%")
    return p


def main():
    print(BANNER)
    pipeline, _ = load_or_train()

    while True:
        print(MENU)
        choice = input("  Select option: ").strip()

        if choice == "1":
            detect_single(pipeline)
        elif choice == "2":
            detect_batch(pipeline)
        elif choice == "3":
            show_metrics(pipeline)
        elif choice == "4":
            pipeline = retrain(pipeline)
        elif choice == "5":
            print("\n  Goodbye!\n")
            sys.exit(0)
        else:
            print("  [!] Invalid option. Choose 1–5.")


if __name__ == "__main__":
    main()
