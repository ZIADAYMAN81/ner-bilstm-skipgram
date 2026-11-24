"""Vocabulary, word-shape (casing) features and sequence encoding."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PAD, UNK = "<PAD>", "<UNK>"

# Word shape is one of the strongest cues for named entities ("Paris" vs "paris"), and it is
# lost when tokens are lower-cased for the embedding, so it is fed to the model separately.
CASINGS = ["<pad>", "lower", "initial_upper", "all_upper", "mixed", "numeric", "contains_digit", "punctuation", "other"]


def casing(token: str) -> str:
    if token.isdigit():
        return "numeric"
    if any(c.isdigit() for c in token):
        return "contains_digit"
    if not any(c.isalnum() for c in token):
        return "punctuation"
    if token.islower():
        return "lower"
    if token.isupper():
        return "all_upper"
    if token[0].isupper() and token[1:].islower():
        return "initial_upper"
    if any(c.isupper() for c in token):
        return "mixed"
    return "other"


@dataclass
class Vocabulary:
    word2idx: Dict[str, int] = field(default_factory=dict)
    max_len: int = 60

    @classmethod
    def build(cls, sentences: Sequence[Sequence[str]], max_len: int = 60) -> "Vocabulary":
        words = sorted({t.lower() for s in sentences for t in s})
        mapping = {PAD: 0, UNK: 1}
        mapping.update({w: i + 2 for i, w in enumerate(words)})
        return cls(mapping, max_len)

    def __len__(self) -> int:
        return len(self.word2idx)

    def _pad(self, rows: List[List[int]], value: int = 0) -> np.ndarray:
        out = np.full((len(rows), self.max_len), value, dtype=np.int32)
        for i, row in enumerate(rows):
            row = row[: self.max_len]
            out[i, : len(row)] = row
        return out

    def encode_words(self, sentences: Sequence[Sequence[str]]) -> np.ndarray:
        unk = self.word2idx[UNK]
        return self._pad([[self.word2idx.get(t.lower(), unk) for t in s] for s in sentences])

    def encode_casing(self, sentences: Sequence[Sequence[str]]) -> np.ndarray:
        return self._pad([[CASINGS.index(casing(t)) for t in s] for s in sentences])

    def encode_labels(self, labels: Sequence[Sequence[int]]) -> np.ndarray:
        return self._pad([list(l) for l in labels])  # 0 is "O"; padded positions are masked anyway

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"max_len": self.max_len, "word2idx": self.word2idx}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["word2idx"], d["max_len"])
