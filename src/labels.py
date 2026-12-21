"""Label definitions shared by every member. Never retype these elsewhere."""

# 6-class labels in a fixed order (id 0 to 5), from least to most truthful
LABELS_6 = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
LABEL2ID_6 = {label: i for i, label in enumerate(LABELS_6)}
ID2LABEL_6 = {i: label for label, i in LABEL2ID_6.items()}

# Binary mapping: the three least truthful labels count as FAKE
FAKE_LABELS = {"pants-fire", "false", "barely-true"}
LABELS_2 = ["FAKE", "REAL"]
LABEL2ID_2 = {"FAKE": 0, "REAL": 1}
ID2LABEL_2 = {0: "FAKE", 1: "REAL"}


def six_to_binary(label: str) -> int:
    """Map a 6-class label string to a binary id (0 = FAKE, 1 = REAL)."""
    if label not in LABEL2ID_6:
        raise ValueError(f"Unknown LIAR label: {label!r}")
    return LABEL2ID_2["FAKE"] if label in FAKE_LABELS else LABEL2ID_2["REAL"]
