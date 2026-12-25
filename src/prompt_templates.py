"""Prompt template for the LLM experiments (M2, M3) and QLoRA training (M4).

The binary and 6-class prompts differ only in the label list and the
instruction on which label to output. Definitions paraphrase PolitiFact's
Truth-O-Meter ratings (cite PolitiFact in the report).
"""

LABELS_BINARY = ["FAKE", "REAL"]

LABELS_6CLASS = ["pants-fire", "false", "barely-true",
                 "half-true", "mostly-true", "true"]

RATING_DEFINITIONS = """pants-fire: The statement is not accurate and makes a ridiculous claim.
false: The statement is not accurate.
barely-true: The statement contains some truth but ignores critical facts.
half-true: The statement is partially accurate but leaves out important details.
mostly-true: The statement is accurate but needs clarification or additional information.
true: The statement is accurate and nothing significant is missing."""


def get_system_prompt(task):
    """System message for the given task ('binary' or '6class')."""
    if task == "binary":
        label_rule = ("FAKE means the rating is pants-fire, false or barely-true.\n"
                      "REAL means the rating is half-true, mostly-true or true.\n\n"
                      "Answer with exactly one word: FAKE or REAL.")
    elif task == "6class":
        label_rule = ("Answer with exactly one label: "
                      + ", ".join(LABELS_6CLASS) + ".")
    else:
        raise ValueError(f"Unknown task: {task}")

    return (
        "You are a political fact-checking assistant. You rate short political "
        "statements on PolitiFact's truthfulness scale.\n\n"
        f"Ratings:\n{RATING_DEFINITIONS}\n\n"
        f"{label_rule}\n"
        "Output the label only, with no explanation and no punctuation."
    )


def format_statement(statement):
    """How a claim is shown to the model (same for examples and real claims)."""
    return f"Statement: {statement}"


def build_messages(statement, task, examples=None):
    """Chat messages: system prompt, optional few-shot turns, then the claim.

    examples: list of {"statement": str, "answer": str} dicts, or None for zero-shot.
    """
    messages = [{"role": "system", "content": get_system_prompt(task)}]
    for ex in examples or []:
        messages.append({"role": "user", "content": format_statement(ex["statement"])})
        messages.append({"role": "assistant", "content": ex["answer"]})
    messages.append({"role": "user", "content": format_statement(statement)})
    return messages
