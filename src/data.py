"""Shared LIAR loader. Every member loads data through load_liar()."""
import csv
import os
import urllib.request
import warnings
import zipfile

import pandas as pd

from src.labels import LABEL2ID_6, ID2LABEL_2, six_to_binary
from src.preprocess import clean_text

DATA_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"

# The TSV files have no header row; these are the 14 columns in order
COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "speaker_job",
    "state", "party",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts",
    "context",
]
COUNT_COLS = COLUMNS[8:13]   # "credit history" columns (can leak labels: don't use as features)
TEXT_COLS = [c for c in COLUMNS if c not in COUNT_COLS]

SPLIT_FILES = {"train": "train.tsv", "validation": "valid.tsv", "test": "test.tsv"}
EXPECTED_ROWS = {"train": 10269, "validation": 1284, "test": 1283}


def _find_file(root: str, filename: str) -> str:
    """Find a file anywhere under root (the zip may extract into a subfolder)."""
    for dirpath, _, files in os.walk(root):
        if filename in files:
            return os.path.join(dirpath, filename)
    raise FileNotFoundError(f"{filename} not found under {root}")


def download_liar(data_dir: str) -> None:
    """Download and unzip LIAR into data_dir, unless it is already there."""
    os.makedirs(data_dir, exist_ok=True)
    try:
        for fname in SPLIT_FILES.values():
            _find_file(data_dir, fname)
        print(f"LIAR already present in {data_dir}")
        return
    except FileNotFoundError:
        pass

    zip_path = os.path.join(data_dir, "liar_dataset.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading LIAR from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    print(f"Extracted LIAR to {data_dir}")


def read_split(path: str) -> pd.DataFrame:
    """Read one LIAR TSV file.

    quoting=QUOTE_NONE matters: statements contain quote marks, and the
    default setting merges rows and silently loses data.
    """
    df = pd.read_csv(
        path, sep="\t", header=None, names=COLUMNS,
        quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False,
        encoding="utf-8",
    )
    for col in TEXT_COLS:
        df[col] = df[col].fillna("").astype(str).str.strip()
    for col in COUNT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_liar(data_dir: str, drop_train_overlap: bool = True) -> dict:
    """Load all three splits with labels and cleaned text added.

    Returns {"train": df, "validation": df, "test": df}. Each df gets:
      label_6        int 0-5 (order in src/labels.py)
      label_2        int 0 = FAKE, 1 = REAL
      label_2_name   "FAKE" / "REAL"
      statement_clean  cleaned statement, original casing
      split          split name

    drop_train_overlap=True removes training statements that also appear in
    validation or test (prevents leakage). Everyone must use the same setting.
    """
    download_liar(data_dir)
    splits = {}
    for split, fname in SPLIT_FILES.items():
        df = read_split(_find_file(data_dir, fname))

        if len(df) != EXPECTED_ROWS[split]:
            warnings.warn(
                f"{split}: {len(df)} rows, expected {EXPECTED_ROWS[split]}. "
                "Check the file and the read settings."
            )

        unknown = set(df["label"]) - set(LABEL2ID_6)
        if unknown:
            raise ValueError(f"{split}: unknown labels {unknown}")

        df["label_6"] = df["label"].map(LABEL2ID_6)
        df["label_2"] = df["label"].map(six_to_binary)
        df["label_2_name"] = df["label_2"].map(ID2LABEL_2)
        df["statement_clean"] = df["statement"].map(clean_text)
        df["split"] = split
        splits[split] = df

    if drop_train_overlap:
        held_out = set(
            pd.concat([splits["validation"], splits["test"]])["statement_clean"].str.lower()
        )
        mask = splits["train"]["statement_clean"].str.lower().isin(held_out)
        print(f"Dropping {mask.sum()} training rows that also appear in validation/test")
        splits["train"] = splits["train"][~mask].reset_index(drop=True)

    return splits

# ----------------------------------------------------------------------
# 500-claim test subset (used by every model so LLM results are comparable)
# ----------------------------------------------------------------------
SUBSET_FILENAME = "test_subset_500_ids.csv"


def subset_path(data_dir: str) -> str:
    """Where the subset ID file lives: <project>/data/splits/test_subset_500_ids.csv"""
    return os.path.join(os.path.dirname(data_dir), "splits", SUBSET_FILENAME)


def load_test_subset(test_df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Return the rows of test_df listed in the subset file, in the file's order."""
    ids = pd.read_csv(path, dtype={"id": str})["id"]
    subset = test_df.set_index("id").loc[ids].reset_index()
    if len(subset) != len(ids):
        raise ValueError("Some subset IDs were not found in the test set")
    return subset
