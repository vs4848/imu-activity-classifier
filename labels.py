"""The label sets this project can train on."""

TASKS = {
    "activity": ["sitting", "standing", "walking", "running"],
    "posture": ["good_posture", "bad_posture"],
}

ALL_LABELS = [label for labels in TASKS.values() for label in labels]
