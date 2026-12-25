"""Single entry point for the prompt and parser.
Used by Member C's experiments, Member D's QLoRA training and the demo."""
from src.prompt_templates import build_messages, get_system_prompt  # noqa: F401
from src.output_parser import parse_output
from src.evaluate import INVALID
from src.labels import LABELS_2, LABELS_6


def parse_label(text, task="binary"):
    """Raw model text -> label id (0 to n-1), or INVALID if it can't be read."""
    parsed = parse_output(text, task)
    if parsed is None:
        return INVALID
    labels = LABELS_2 if task == "binary" else LABELS_6
    lookup = {label.lower(): i for i, label in enumerate(labels)}
    return lookup.get(parsed.lower(), INVALID)
