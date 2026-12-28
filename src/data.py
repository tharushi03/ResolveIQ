"""Data loading and splitting for the ResolveIQ / SmartTriage project.

Two Hugging Face datasets are used:

A. ``Tobi-Bueck/customer-support-tickets``  (61,765 rows, CC BY-NC 4.0)
   Real customer-support tickets, bilingual en/de, with ``queue`` (routing),
   ``priority``, ``type`` and an ``answer`` for 78.7% of rows.

B. ``shreyabatra6/it-ticket-triage``  (3,996 rows, Apache-2.0)
   Synthetic IT help-desk tickets with 8 categories and 4 priorities.

Two structural traps in dataset A drive most of the code below:

1. ``priority`` in {critical, very_low} occurs *only* where ``type`` is null,
   and ``type`` is null only for the 13,178 German rows that use the extended
   52-queue taxonomy. Feeding ``type`` to a priority model leaks the label.
2. The ``queue`` label space is language-dependent: English tickets use only
   10 queues, German tickets use 52. A single 52-class head trained on the
   union is mostly learning "is this German?".
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import pandas as pd

HF_DATASET_A = "Tobi-Bueck/customer-support-tickets"
HF_DATASET_B = "shreyabatra6/it-ticket-triage"

#: Priority levels ordered from least to most urgent. Used for ordinal error.
PRIORITY_ORDER = ["very_low", "low", "medium", "high", "critical"]

#: Priorities that dataset A only ever assigns to German tickets.
DE_ONLY_PRIORITIES = {"critical", "very_low"}

#: The 10 queues that appear for English tickets in dataset A.
EN_QUEUES = [
    "Billing and Payments",
    "Customer Service",
    "General Inquiry",
    "Human Resources",
    "IT Support",
    "Product Support",
    "Returns and Exchanges",
    "Sales and Pre-Sales",
    "Service Outages and Maintenance",
    "Technical Support",
]


def _cache_dir() -> str:
    """Keep the Hugging Face cache off the C: drive, which is nearly full."""
    return os.environ.setdefault("HF_HOME", r"D:\hf_cache")


def _stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


@dataclass
class DatasetA:
    """Dataset A with the leaky and redundant columns handled."""

    frame: pd.DataFrame
    dropped_rows: dict = field(default_factory=dict)

    @property
    def text(self) -> pd.Series:
        return self.frame["text"]


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame

    def sizes(self) -> str:
        return f"train={len(self.train)}  test={len(self.test)}"

    def __iter__(self):
        """Allow ``train, test = split`` as well as ``split.train``."""
        yield self.train
        yield self.test


@dataclass
class ThreeWaySplit:
    """A train / calibration / test split.

    The calibration split exists so the abstention threshold can be chosen
    without looking at the test labels. Choosing it on the test set and then
    reporting test numbers would publish the best point on a curve that was
    chosen after the fact.
    """

    train: pd.DataFrame
    calib: pd.DataFrame
    test: pd.DataFrame

    def sizes(self) -> str:
        return (
            f"train={len(self.train)}  calib={len(self.calib)}  test={len(self.test)}"
        )

    def __iter__(self):
        yield self.train
        yield self.calib
        yield self.test


def load_dataset_a(
    *,
    dedup: bool = True,
    drop_leaky_type: bool = True,
) -> DatasetA:
    """Load dataset A and build a single ``text`` field.

    Parameters
    ----------
    dedup:
        Remove rows whose ticket body already appeared. 27.2% of rows are
        exact body duplicates, so a random split without this leaks test
        bodies into training.
    drop_leaky_type:
        Drop the ``type`` column. ``priority in {critical, very_low}`` holds
        exactly when ``type`` is null, so ``type`` is a label shortcut.
    """
    from datasets import load_dataset

    _cache_dir()
    df = load_dataset(HF_DATASET_A)["train"].to_pandas()
    dropped: dict = {}

    df["text"] = (
        df["subject"].fillna("").astype(str).str.strip()
        + " "
        + df["body"].fillna("").astype(str).str.strip()
    ).str.strip()

    if dedup:
        before = len(df)
        df = df.drop_duplicates(subset=["body"]).reset_index(drop=True)
        dropped["duplicate_body"] = before - len(df)

    if drop_leaky_type and "type" in df.columns:
        df = df.drop(columns=["type"])

    df = df.reset_index(drop=True)
    return DatasetA(frame=df, dropped_rows=dropped)


def load_dataset_b() -> pd.DataFrame:
    """Load dataset B (synthetic IT triage) with all splits concatenated."""
    from datasets import load_dataset

    _cache_dir()
    ds = load_dataset(HF_DATASET_B)
    df = pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)
    df["text"] = (
        df["subject"].fillna("").astype(str).str.strip()
        + " "
        + df["body"].fillna("").astype(str).str.strip()
    ).str.strip()
    return df


ZENODO_RECORD = "7384758"
ZENODO_FILES = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
ZENODO_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"


def _zenodo_cache_dir() -> str:
    """Keep the downloaded archive off the C: drive, which is nearly full."""
    base = os.environ.setdefault("HF_HOME", r"D:\hf_cache")
    return os.path.join(base, "resolveiq_data", "zenodo")


def _download_zenodo_files(cache_dir: str) -> dict:
    """Download the four Zenodo CSVs if they are not already cached."""
    import urllib.request

    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for name in ZENODO_FILES:
        path = os.path.join(cache_dir, name)
        if not os.path.exists(path):
            url = ZENODO_URL.format(record=ZENODO_RECORD, name=name)
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            with open(path, "wb") as fh:
                fh.write(payload)
        paths[name] = path
    return paths


def load_zenodo(data_dir: str | None = None, *, allow_download: bool = True) -> pd.DataFrame:
    """Load the Zenodo IT-support tickets (record 7384758).

    These are real tickets with a human-verified ``category_truth`` label, so
    they are the honest test set for the synthetic dataset B. The label space
    (``Software``, ``Fileservice``, ``O365``, ...) differs from dataset B's, so
    :func:`shared_topic_map` is used to compare the two.

    The archive is downloaded once into the cache folder. Set ``data_dir`` to
    read from a local copy instead.
    """
    if data_dir is None:
        local = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
        )
        if all(
            os.path.exists(os.path.join(local, name))
            for name in ("X_train.csv", "y_train.csv")
        ):
            data_dir = local
        elif allow_download:
            data_dir = _zenodo_cache_dir()
            _download_zenodo_files(data_dir)
        else:
            raise FileNotFoundError(
                "Zenodo archive not found. Expected X_train.csv / X_test.csv / "
                "y_train.csv / y_test.csv, or allow the download."
            )

    def _read(name: str) -> pd.DataFrame:
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found.")
        return pd.read_csv(path)

    X = pd.concat([_read("X_train.csv"), _read("X_test.csv")], ignore_index=True)
    y = pd.concat([_read("y_train.csv"), _read("y_test.csv")], ignore_index=True)
    df = X.merge(y, on="id", how="inner")
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category_truth"].astype(str).str.strip()
    return df


#: Mapping of dataset B categories and Zenodo categories onto a shared topic
#: vocabulary, so a model trained on one can be tested on the other.
SHARED_TOPIC_B = {
    "Software": "software",
    "Access/Accounts": "access",
    "Hardware": "hardware",
    "Network": "network",
    "Email": "email",
    "Printer": "hardware",
    "Security": "other",
    "Other": "other",
}

SHARED_TOPIC_ZENODO = {
    "Software": "software",
    "Active Directory": "access",
    "Fileservice": "access",
    "O365": "email",
    "Computer-Services": "hardware",
    "EOL": "other",
    "Support general": "other",
}


def shared_topic_map(frame: pd.DataFrame, mapping: dict, column: str = "category") -> pd.Series:
    """Map a label column onto the shared topic vocabulary."""
    return frame[column].map(mapping)


def body_group_split(
    df: pd.DataFrame,
    *,
    text_col: str = "text",
    test_size: float = 0.2,
    seed: int = 42,
) -> Split:
    """Split by hashing the ticket body.

    Hashing keeps every duplicate of one body inside a single side of the
    split, which is what stops near-identical tickets from leaking.
    """
    bucket = df[text_col].map(lambda t: int(_stable_hash(t)[:8], 16) / 0xFFFFFFFF)
    is_test = bucket < test_size
    return Split(train=df[~is_test].reset_index(drop=True),
                 test=df[is_test].reset_index(drop=True))


def body_group_split3(
    df: pd.DataFrame,
    *,
    text_col: str = "text",
    test_size: float = 0.2,
    calib_size: float = 0.2,
    seed: int = 42,
) -> ThreeWaySplit:
    """Split into train / calibration / test by hashing the ticket body.

    The same hashing scheme as :func:`body_group_split`, with the leftover
    split one more time. A ticket body lands in exactly one of the three
    parts, so no duplicate can straddle the boundary.
    """
    bucket = df[text_col].map(lambda t: int(_stable_hash(t)[:8], 16) / 0xFFFFFFFF)
    is_test = bucket < test_size
    is_calib = (~is_test) & (bucket < test_size + calib_size)
    return ThreeWaySplit(
        train=df[~is_test & ~is_calib].reset_index(drop=True),
        calib=df[is_calib].reset_index(drop=True),
        test=df[is_test].reset_index(drop=True),
    )


def label_report(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Rows, share and class count for one label column.

    ``is_minority`` marks classes at or below 5% of the data, which are the
    ones that need class weights or merging before training.
    """
    counts = df[label].value_counts(dropna=False)
    return pd.DataFrame(
        {
            "count": counts,
            "pct": (counts / len(df) * 100).round(2),
            "is_minority": counts <= len(df) * 0.05,
        }
    )


def priority_ordinal_errors(y_true, y_pred) -> pd.DataFrame:
    """Signed distance between true and predicted priority levels.

    Confusing Critical with Low is far costlier than Low with Medium, so a
    plain accuracy hides the difference. Rows where either label is outside
    the known scale are dropped.
    """
    order = {p: i for i, p in enumerate(PRIORITY_ORDER)}
    frame = pd.DataFrame({"true": list(y_true), "pred": list(y_pred)})
    frame = frame[frame["true"].isin(order) & frame["pred"].isin(order)]
    frame["true_rank"] = frame["true"].map(order)
    frame["pred_rank"] = frame["pred"].map(order)
    frame["signed_error"] = frame["pred_rank"] - frame["true_rank"]
    return frame
