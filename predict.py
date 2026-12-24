"""Show the risk for one company from the data file.

Run:  python predict.py 10      (10 is the row number)
"""
import sys

import joblib

from train import MODEL_FILE, load_data


def main():
    row = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    df = load_data()
    if not 0 <= row < len(df):
        sys.exit(f"Choose a row from 0 to {len(df) - 1}")

    saved = joblib.load(MODEL_FILE)
    company = df.drop(columns="class").iloc[[row]]
    risk = saved["model"].predict_proba(company)[0, 1]

    print(f"Company in row {row}")
    print(f"  Estimated risk: {risk:.1%}")
    print("  Result:", "needs a closer look" if risk >= saved["threshold"] else "no alarm")
    print("  What really happened:", "went bankrupt" if df["class"].iloc[row] == 1 else "kept operating")
    print("  (Most rows were used in training, so this is a demo, not a test.)")


if __name__ == "__main__":
    main()
