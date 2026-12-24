"""Train a classifier from the recordings in data/raw/.

Usage: python train.py [--task activity|posture] [--data data/raw]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, extract_features, make_windows
from labels import TASKS


def load_sessions(data_dir, classes):
    """Return (label, round_id, DataFrame) for each CSV with a known label.

    The timestamp in the filename is the round: collect_round.py gives all
    four activities from one mounting the same one.
    """
    data_dir = Path(data_dir)
    sessions = []
    for path in sorted(data_dir.glob("*.csv")):
        label, _, round_id = path.stem.rpartition("_")
        if label not in classes:
            print(f"Skipping {path.name}: not part of this task")
            continue
        sessions.append((label, round_id, pd.read_csv(path)))
    if not sessions:
        sys.exit(f"No labeled CSVs found in {data_dir}. "
                 "Record some with collect_round.py first.")
    return sessions


def build_dataset(sessions):
    """Windows + features for every session -> X, y, groups arrays."""
    rows, y, groups = [], [], []
    for label, round_id, df in sessions:
        for window in make_windows(df):
            feats = extract_features(window)
            rows.append([feats[name] for name in FEATURE_NAMES])
            y.append(label)
            groups.append(round_id)
    return np.array(rows), np.array(y), np.array(groups)


def cross_validate(X, y, groups):
    """Predict every window with a model that never saw its recording group.

    Each fold holds out one whole round. A round is one mounting of the sensor,
    so the score reflects taking the unit off and putting it back on.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    for label in sorted(set(y)):
        if len(set(groups[y == label])) < 2:
            sys.exit(f"Need >=2 rounds of '{label}' to hold one out. "
                     "Record more data.")
    return cross_val_predict(RandomForestClassifier(random_state=42),
                             X, y, groups=groups, cv=LeaveOneGroupOut())


def train_and_evaluate(data_dir, classes, model_path, reports_dir):
    """Load, extract features, cross-validate, then save a model fit on it all.

    Returns the held-out accuracy.
    """
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                                 classification_report)

    sessions = load_sessions(data_dir, classes)
    X, y, groups = build_dataset(sessions)
    missing = set(classes) - set(y)
    if missing:
        sys.exit(f"No usable data for: {sorted(missing)}. Record some first.")
    simulated = any("simulated" in g for g in groups)
    if simulated:
        print("SIMULATED DATA: this score says nothing about real people.")
    print(f"{len(sessions)} sessions, {len(set(groups))} rounds -> "
          f"{len(X)} windows, {X.shape[1]} features")

    y_pred = cross_validate(X, y, groups)
    accuracy = accuracy_score(y, y_pred)
    print("\nAccuracy on each held-out round:")
    for g in sorted(set(groups)):
        held = groups == g
        print(f"  {g}: {accuracy_score(y[held], y_pred[held]):.1%}")
    print(f"\nHeld-out accuracy: {accuracy:.1%} "
          f"(guessing scores {1 / len(classes):.0%})\n")
    print(classification_report(y, y_pred, labels=classes, zero_division=0))

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay.from_predictions(y, y_pred, labels=classes)
    disp.figure_.suptitle("Held-out confusion matrix"
                          + (" (simulated data)" if simulated else ""))
    disp.figure_.savefig(reports_dir / "confusion_matrix.png", dpi=150,
                         bbox_inches="tight")
    plt.close(disp.figure_)

    model = RandomForestClassifier(random_state=42).fit(X, y)
    joblib.dump({"model": model, "feature_names": list(FEATURE_NAMES),
                 "classes": list(classes)}, model_path)
    print(f"Saved model to {model_path}; confusion matrix in {reports_dir}/")
    return accuracy


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=TASKS, default="activity")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reports", default=None)
    args = ap.parse_args()
    train_and_evaluate(args.data, TASKS[args.task],
                       args.out or f"model_{args.task}.pkl",
                       args.reports or f"reports/{args.task}")
