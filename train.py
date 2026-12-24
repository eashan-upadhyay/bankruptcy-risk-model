"""Train a model that flags companies at risk of bankruptcy within one year.

Run:  python train.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")          # save charts to a file instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

DATA_FILE = "data/5year.arff"
MODEL_FILE = "model.joblib"
TARGET_RECALL = 0.80           # we want to catch at least 80% of bankruptcies
SEED = 42


def load_data(path=DATA_FILE):
    """Read the file, turn the label into 0/1 and remove repeated rows."""
    raw, _ = arff.loadarff(path)
    df = pd.DataFrame(raw)
    df["class"] = df["class"].astype(int)
    return df.drop_duplicates().reset_index(drop=True)


def split_data(df):
    """60% to learn from, 20% to make choices with, 20% for one final test."""
    X, y = df.drop(columns="class"), df["class"]
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_models():
    """A simple model and a stronger one, so we can see if complexity pays off."""
    logistic = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),   # fill gaps, remember where they were
        QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=SEED),
        LogisticRegression(max_iter=3000))
    boosting = HistGradientBoostingClassifier(random_state=SEED)  # handles gaps by itself
    return {"Logistic regression": logistic, "Gradient boosting": boosting}


def choose_threshold(y_true, risk, target_recall=TARGET_RECALL):
    """Highest alarm level that still catches the target share of bankruptcies."""
    for threshold in np.sort(np.unique(risk))[::-1]:
        if recall_score(y_true, risk >= threshold) >= target_recall:
            return float(threshold)
    return 0.0


def main():
    df = load_data()
    print(f"{len(df)} companies, {df['class'].mean():.1%} went bankrupt\n")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # 1. Compare the models on the validation data
    print("Average precision on validation data (random guessing = "
          f"{y_val.mean():.2f})")
    models, scores = build_models(), {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores[name] = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"  {name}: {scores[name]:.2f}")

    # 2. Keep the best one and choose when it should raise an alarm
    best = max(scores, key=scores.get)
    model = models[best]
    threshold = choose_threshold(y_val, model.predict_proba(X_val)[:, 1])
    print(f"\nChosen model: {best}, alarm threshold: {threshold:.4f}")

    # 3. One final check on companies that were never used above
    risk = model.predict_proba(X_test)[:, 1]
    alarm = risk >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, alarm).ravel()
    print("\nFinal test")
    print(f"  Bankruptcies caught:   {tp} of {tp + fn} (recall {recall_score(y_test, alarm):.0%})")
    print(f"  Alarms that were right: {tp} of {tp + fp} (precision {precision_score(y_test, alarm):.0%})")

    # 4. Save a chart and the model
    precision, recall, _ = precision_recall_curve(y_test, risk)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision, label=best)
    ax.axhline(y_test.mean(), linestyle="--", color="grey", label="Random guessing")
    ax.scatter([tp / (tp + fn)], [tp / (tp + fp)], color="tab:red", zorder=3, label="Chosen threshold")
    ax.set_xlabel("Recall (share of bankruptcies caught)")
    ax.set_ylabel("Precision (share of alarms that were right)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("precision_recall.png", dpi=120)

    joblib.dump({"model": model, "threshold": threshold}, MODEL_FILE)
    print(f"\nSaved {MODEL_FILE} and precision_recall.png")


if __name__ == "__main__":
    main()
