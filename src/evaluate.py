"""Shared evaluation tools.

Every member scores, times and saves results with these functions, so all
models are measured the same way and merge into one comparison table.
"""
import datetime
import glob
import json
import os
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.labels import LABELS_2, LABELS_6

INVALID = -1   # use as pred_label when an LLM output cannot be parsed
TASKS = {"binary": LABELS_2, "6class": LABELS_6}
EVAL_SETS = ("test_full", "test_subset500", "validation")
REQUIRED_PRED_COLS = ["id", "gold_label", "pred_label", "valid_output", "latency_ms"]


# ----------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------
def label_names(task: str) -> list:
    if task not in TASKS:
        raise ValueError(f"task must be one of {list(TASKS)}, got {task!r}")
    return TASKS[task]


def result_name(model: str, config: str, task: str, eval_set: str) -> str:
    """Standard file name, e.g. M2_fewshot3_binary_test_subset500"""
    label_names(task)
    if eval_set not in EVAL_SETS:
        raise ValueError(f"eval_set must be one of {EVAL_SETS}, got {eval_set!r}")
    return f"{model}_{config}_{task}_{eval_set}"


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def compute_metrics(y_true, y_pred, task: str) -> dict:
    """Accuracy, macro-F1, weighted-F1 and per-class scores.

    Predictions equal to INVALID count as wrong (never skipped); their share
    is reported separately as invalid_rate.
    """
    names = label_names(task)
    labels = list(range(len(names)))
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"{len(y_true)} gold labels but {len(y_pred)} predictions")
    bad_gold = set(np.unique(y_true)) - set(labels)
    if bad_gold:
        raise ValueError(f"Gold labels outside {labels}: {bad_gold}")
    bad_pred = set(np.unique(y_pred)) - set(labels) - {INVALID}
    if bad_pred:
        raise ValueError(f"Predictions outside {labels} (and not INVALID): {bad_pred}")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "invalid_rate": float((y_pred == INVALID).mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(names)
        },
    }


def plot_confusion_matrix(y_true, y_pred, task: str, title: str, path: str = None):
    """Row-normalized confusion matrix (each row sums to 100%), with counts.

    An extra 'invalid' column appears only if some predictions are INVALID.
    """
    names = label_names(task)
    labels = list(range(len(names)))
    y_pred = np.asarray(y_pred, dtype=int)
    has_invalid = bool((y_pred == INVALID).any())
    cols = labels + ([INVALID] if has_invalid else [])
    col_names = names + (["invalid"] if has_invalid else [])

    counts = confusion_matrix(y_true, y_pred, labels=cols)[: len(labels)]
    row_totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float),
                       where=row_totals > 0)

    size = (4.8, 4.0) if task == "binary" else (8.0, 6.4)
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(shares.shape[0]):
        for j in range(shares.shape[1]):
            color = "white" if shares[i, j] > 0.6 else "#191919"
            ax.text(j, i, f"{counts[i, j]}\n{shares[i, j]:.0%}",
                    ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(col_names)), col_names,
                  rotation=30 if task == "6class" else 0,
                  ha="right" if task == "6class" else "center")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(False)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------
# torch is imported once, lazily. If it is missing or fails to load, the
# GPU helpers switch off instead of crashing the run.
# ----------------------------------------------------------------------
_TORCH = "unchecked"


def _get_torch():
    """Import torch once; return None if it is missing or broken."""
    global _TORCH
    if isinstance(_TORCH, str):
        try:
            import torch
            _TORCH = torch
        except Exception as err:   # ImportError or a broken install/session
            print(f"[evaluate] torch unavailable ({type(err).__name__}); "
                  "GPU sync and VRAM readings are disabled")
            _TORCH = None
    return _TORCH


def _gpu_ready() -> bool:
    torch = _get_torch()
    return torch is not None and torch.cuda.is_available()


# ----------------------------------------------------------------------
# Timing and memory (same method for every model)
# ----------------------------------------------------------------------
def _sync_gpu():
    """Wait for queued GPU work to finish so timings are real."""
    if _gpu_ready():
        _get_torch().cuda.synchronize()


def time_per_item(predict_one, items, warmup: int = 5, show_progress: bool = True):
    """Run predict_one(item) on every item with batch size 1.

    The first `warmup` items are run once beforehand without timing.
    Returns (outputs, latencies_ms), both in the same order as items.
    """
    items = list(items)
    for item in items[:warmup]:
        predict_one(item)
    _sync_gpu()

    iterator = items
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(items, desc="Timing per item")

    outputs, latencies = [], []
    for item in iterator:
        start = time.perf_counter()
        out = predict_one(item)
        _sync_gpu()
        latencies.append((time.perf_counter() - start) * 1000)
        outputs.append(out)
    return outputs, latencies


def measure_throughput(predict_batch, items, batch_size: int, warmup_batches: int = 1) -> float:
    """Items per second when running predict_batch(list_of_items) in batches."""
    items = list(items)
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    for batch in batches[:warmup_batches]:
        predict_batch(batch)
    _sync_gpu()
    start = time.perf_counter()
    for batch in batches:
        predict_batch(batch)
    _sync_gpu()
    return len(items) / (time.perf_counter() - start)


def reset_peak_vram():
    """Call right before the run you want to measure."""
    if _gpu_ready():
        torch = _get_torch()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb():
    """Peak GPU memory since the last reset, in GB (None on CPU)."""
    if _gpu_ready():
        return round(_get_torch().cuda.max_memory_allocated() / 1024 ** 3, 3)
    return None


def size_on_disk_mb(path: str) -> float:
    """Size of a file or folder (e.g. a saved model or adapter) in MB."""
    if os.path.isfile(path):
        return round(os.path.getsize(path) / 1024 ** 2, 2)
    total = sum(os.path.getsize(os.path.join(d, f))
                for d, _, files in os.walk(path) for f in files)
    return round(total / 1024 ** 2, 2)


def environment_info() -> dict:
    """Hardware and library versions, stored with every result."""
    info = {"python": platform.python_version(),
            "date": datetime.datetime.now().isoformat(timespec="seconds")}
    for lib in ("transformers", "sklearn", "peft", "bitsandbytes"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            info[lib] = None
    torch = _get_torch()
    info["torch"] = torch.__version__ if torch is not None else None
    info["gpu"] = torch.cuda.get_device_name(0) if _gpu_ready() else "CPU only"
    return info


# ----------------------------------------------------------------------
# Saving results
# ----------------------------------------------------------------------
def save_predictions(pred_df: pd.DataFrame, path: str):
    missing = [c for c in REQUIRED_PRED_COLS if c not in pred_df.columns]
    if missing:
        raise ValueError(f"Predictions are missing columns: {missing}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pred_df.to_csv(path, index=False)


def save_metrics_json(path: str, *, model, config, task, eval_set, metrics,
                      latency_ms_mean=None, throughput_per_s=None, peak_vram_gb=None,
                      train_time_min=None, size_mb=None, notes="") -> dict:
    record = {
        "model": model, "config": config, "task": task, "eval_set": eval_set,
        "metrics": metrics,
        "compute": {
            "latency_ms_mean": latency_ms_mean,
            "throughput_per_s": throughput_per_s,
            "peak_vram_gb": peak_vram_gb,
            "train_time_min": train_time_min,
            "size_mb": size_mb,
        },
        "notes": notes,
        "environment": environment_info(),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return record


def evaluate_and_save(results_dir: str, *, model, config, task, eval_set, ids, gold, pred,
                      latencies_ms=None, statements=None, raw_outputs=None, confidences=None,
                      throughput_per_s=None, peak_vram_gb=None, train_time_min=None,
                      size_mb=None, notes="", show_plot=True) -> dict:
    """One call per run: scores it, saves predictions CSV, metrics JSON and
    confusion matrix to the shared results folders, and prints a summary."""
    name = result_name(model, config, task, eval_set)
    pred = np.asarray(pred, dtype=int)

    df = pd.DataFrame({
        "id": list(ids),
        "gold_label": np.asarray(gold, dtype=int),
        "pred_label": pred,
        "valid_output": pred != INVALID,
        "latency_ms": (np.asarray(latencies_ms, dtype=float)
                       if latencies_ms is not None else np.nan),
    })
    if statements is not None:
        df.insert(1, "statement", list(statements))
    if raw_outputs is not None:
        df["raw_output"] = list(raw_outputs)
    if confidences is not None:
        df["confidence"] = np.asarray(confidences, dtype=float)

    metrics = compute_metrics(df["gold_label"], df["pred_label"], task)
    latency_mean = float(df["latency_ms"].mean()) if latencies_ms is not None else None

    save_predictions(df, os.path.join(results_dir, "predictions", f"{name}.csv"))
    record = save_metrics_json(
        os.path.join(results_dir, "metrics", f"{name}.json"),
        model=model, config=config, task=task, eval_set=eval_set, metrics=metrics,
        latency_ms_mean=latency_mean, throughput_per_s=throughput_per_s,
        peak_vram_gb=peak_vram_gb, train_time_min=train_time_min,
        size_mb=size_mb, notes=notes)

    fig = plot_confusion_matrix(df["gold_label"], df["pred_label"], task,
                                title=f"{model} {config} | {task} | {eval_set}",
                                path=os.path.join(results_dir, "figures", f"cm_{name}.png"))
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    lat_text = f"{latency_mean:.2f} ms/claim" if latency_mean is not None else "no timing"
    print(f"{name}: accuracy {metrics['accuracy']:.3f} | macro-F1 {metrics['macro_f1']:.3f} "
          f"| invalid {metrics['invalid_rate']:.1%} | {lat_text}")
    return record


# ----------------------------------------------------------------------
# Merging everyone's results
# ----------------------------------------------------------------------
def build_comparison_table(results_dir: str) -> pd.DataFrame:
    """One row per saved run, from every metrics JSON in results/metrics/."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "metrics", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        m = r["metrics"]
        rows.append({
            "model": r["model"], "config": r["config"], "task": r["task"],
            "eval_set": r["eval_set"], "n": m["n"],
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"], "invalid_rate": m["invalid_rate"],
            **r["compute"],
        })
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows)
            .sort_values(["task", "eval_set", "macro_f1"], ascending=[True, True, False])
            .reset_index(drop=True))
