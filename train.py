"""Train the seated activity classifier from data/raw/ sessions.

Usage: python train.py [--data data/raw] [--out model.pkl]
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, extract_features, make_windows

CLASSES = ["still_work", "slouching", "stretching"]


def load_sessions(data_dir):
    """Return list of (label, session_id, DataFrame) from data_dir CSVs."""
    data_dir = Path(data_dir)
    sessions = []
    for path in sorted(data_dir.glob("*.csv")):
        label = path.stem.rsplit("_", 1)[0]
        if label not in CLASSES:
            print(f"Skipping {path.name}: unknown label '{label}'")
            continue
        sessions.append((label, path.stem, pd.read_csv(path)))
    if not sessions:
        sys.exit(f"No labeled CSVs found in {data_dir}. "
                 "Record some with collect.py first.")
    return sessions


def build_dataset(sessions):
    """Windows + features for every session -> X, y, groups arrays."""
    rows, y, groups = [], [], []
    for label, session_id, df in sessions:
        for window in make_windows(df):
            feats = extract_features(window)
            rows.append([feats[name] for name in FEATURE_NAMES])
            y.append(label)
            groups.append(session_id)
    return np.array(rows), np.array(y), np.array(groups)


def split_by_session(X, y, groups, test_size=0.34, seed=42):
    """Split train/test by whole session so windows never leak across."""
    session_labels = {g: label for g, label in zip(groups, y)}
    per_class = Counter(session_labels.values())
    thin = [c for c in CLASSES if per_class.get(c, 0) < 2]
    if thin:
        sys.exit(f"Need >=2 sessions per class to split by session; "
                 f"classes with <2: {thin}. Record more data.")

    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups))
    # Guard: ensure every class appears in train
    if set(y[train_idx]) != set(CLASSES):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + 1)
        train_idx, test_idx = next(gss.split(X, y, groups))
    return train_idx, test_idx
