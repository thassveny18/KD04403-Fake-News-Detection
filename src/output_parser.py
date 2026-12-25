"""Reads a label out of an LLM's raw text output."""
import re

LABELS = {
    "binary": ["fake", "real"],
    "6class": ["pants-fire", "false", "barely-true",
               "half-true", "mostly-true", "true"],
}


def parse_output(output, task="binary"):
    """Return the label word found in the output, or None if there isn't one.

    1) exact match; 2) a whole label inside the text, longest labels first,
    so "true" is not matched inside "mostly-true".
    """
    if output is None:
        return None
    text = str(output).strip().lower()
    labels = LABELS[task]

    if text in labels:
        return text

    for label in sorted(labels, key=len, reverse=True):
        pattern = r"(?<![a-z-])" + re.escape(label) + r"(?![a-z-])"
        if re.search(pattern, text):
            return label
    return None
