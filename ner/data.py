"""CoNLL-2003 loading.

The original Hugging Face ``conll2003`` loader relies on a dataset script, which ``datasets`` 3.0+
no longer runs, so the identical corpus is loaded from a Parquet mirror instead.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
DATASET_ID = "lhoestq/conll2003"

Split = Tuple[List[List[str]], List[List[int]]]


def clean_tokens(tokens: List[str]) -> List[str]:
    """Strip whitespace; an empty token becomes the unknown-word marker."""
    return [t.strip() or "<UNK>" for t in tokens]


def load_conll2003() -> Dict[str, Split]:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID)
    return {split: ([clean_tokens(ex["tokens"]) for ex in ds[split]], [list(ex["ner_tags"]) for ex in ds[split]])
            for split in ("train", "validation", "test")}
