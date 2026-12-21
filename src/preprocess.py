"""Text cleaning shared by every model, so all members see the same input."""
import re
import unicodedata

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)

# Curly quotes and long dashes -> plain ASCII equivalents
_CHAR_MAP = {
    "\u201c": '"', "\u201d": '"',   # “ ”
    "\u2018": "'", "\u2019": "'",   # ‘ ’
    "\u2013": "-", "\u2014": "-",   # – —
}


def clean_text(text, lowercase: bool = False) -> str:
    """Clean one statement.

    - Normalizes unicode and replaces curly quotes and long dashes
    - Replaces URLs with the placeholder 'URL'
    - Collapses repeated whitespace
    - Lowercases only when asked (use lowercase=True for TF-IDF only;
      transformer models get the original casing)
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    for old, new in _CHAR_MAP.items():
        text = text.replace(old, new)
    text = _URL_RE.sub(" URL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if lowercase:
        text = text.lower()
    return text
