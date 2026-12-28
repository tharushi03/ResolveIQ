"""Every constant the project uses, in one place.

Nothing else in the codebase hard-codes a dataset name, a path, a label or a
threshold. When you want to know "what did we actually use?", this file is
the answer.

The values here are the ones that were measured on the real data. The
comments record *why* each one is what it is.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
#: The project root (the folder holding app.py and src/).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Where the evaluation output is written.
ARTIFACTS_DIR = os.path.join(REPO_ROOT, "artifacts")

#: Where the generated reports are written.
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")

#: An optional local copy of the Zenodo archive. When this folder holds the
#: four CSVs they are used instead of downloading them again.
LOCAL_DATA_DIR = os.path.join(REPO_ROOT, "data")

#: The Hugging Face cache lives on D: because the C: drive has under 2 GB
#: free, and the model downloads are larger than that.
DEFAULT_HF_HOME = r"D:\hf_cache"

#: Where the Zenodo archive is cached after the first download.
ZENODO_CACHE_DIR = os.path.join(DEFAULT_HF_HOME, "resolveiq_data", "zenodo")


def hf_home() -> str:
    """Point the Hugging Face cache at a drive with space.

    Call this before importing ``datasets`` or ``sentence_transformers``.
    """
    return os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
#: Dataset A - real, bilingual customer-support tickets.
#: CC BY-NC 4.0, so the project must stay non-commercial.
HF_DATASET_A = "Tobi-Bueck/customer-support-tickets"

#: Dataset B - synthetic IT help-desk tickets.
#: Apache-2.0.
HF_DATASET_B = "shreyabatra6/it-ticket-triage"

#: The Zenodo record holding real IT tickets with a human-verified label.
#: This is the honest test set for dataset B.
ZENODO_RECORD = "7384758"

#: The four CSVs in that Zenodo record.
ZENODO_FILES = ("X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv")

#: Template for downloading a single file from a Zenodo record.
ZENODO_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"

#: The Sentence-Transformer used for semantic answer matching.
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
#: Priority levels from least to most urgent. The order matters: the ordinal
#: error metric uses the position in this list.
PRIORITY_ORDER = ("very_low", "low", "medium", "high", "critical")

#: The shared topic vocabulary used to compare dataset B with the Zenodo
#: tickets. Both label spaces are folded onto these six topics so a model
#: trained on one can be tested on the other.
SHARED_TOPICS = ("software", "access", "hardware", "network", "email", "other")

#: Dataset B's categories mapped onto :data:`SHARED_TOPICS`.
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

#: The Zenodo categories mapped onto :data:`SHARED_TOPICS`.
SHARED_TOPIC_ZENODO = {
    "Software": "software",
    "Active Directory": "access",
    "Fileservice": "access",
    "O365": "email",
    "Computer-Services": "hardware",
    "EOL": "other",
    "Support general": "other",
}

# --------------------------------------------------------------------------
# Evaluation settings
# --------------------------------------------------------------------------
#: Fraction of tickets held out for testing.
TEST_SIZE = 0.20

#: Seed used everywhere, so every number in the report is reproducible.
SEED = 42

#: A class at or below this share of the data is flagged as a minority class
#: and needs class weights or merging.
MINORITY_CLASS_SHARE = 0.05

#: Cosine similarity above which a retrieved answer counts as matching the
#: gold answer. Exact matching is useless on this corpus: only ~1% of test
#: answers appear verbatim in the training set.
SEMANTIC_MATCH_THRESHOLD = 0.80

# --------------------------------------------------------------------------
# Abstention
# --------------------------------------------------------------------------
#: Fallback abstention threshold, used when calibration is switched off.
#: The calibrated values land near 0.30 (English) and 0.10 (German).
DEFAULT_ABSTAIN_THRESHOLD = 0.55

#: The auto-routed tickets should be this accurate.
TARGET_AUTO_ROUTE_ACCURACY = 0.80

#: ...but only if at least this share of tickets stays auto-routed. Without
#: this floor the calibration would pick a threshold that abstains on
#: everything and is technically perfect.
MIN_AUTO_ROUTE_COVERAGE = 0.40

# --------------------------------------------------------------------------
# Dataset A facts, recorded so the code and the report cannot disagree
# --------------------------------------------------------------------------
#: Priorities that dataset A only ever assigns to German tickets.
DE_ONLY_PRIORITIES = ("critical", "very_low")

#: The ten queues that appear for English tickets. German tickets use 52.
EN_QUEUES = (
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
)

#: Languages in dataset A.
LANGUAGES = ("en", "de")
