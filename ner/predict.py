"""Tag entities in any sentence: ``python -m ner.predict "Angela Merkel visited Paris." --model models/bilstm_casing``."""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple

from .data import LABELS
from .features import Vocabulary

TOKEN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")


def tokenize(text: str) -> List[str]:
    return TOKEN.findall(text)


def group_entities(tokens: List[str], tags: List[str]) -> List[Tuple[str, str]]:
    """Merge IOB2 tags into (entity text, type) spans."""
    spans, words, kind = [], [], None
    for tok, tag in zip(tokens, tags):
        if tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != kind):
            if words:
                spans.append((" ".join(words), kind))
            words, kind = [tok], tag[2:]
        elif tag.startswith("I-"):
            words.append(tok)
        else:
            if words:
                spans.append((" ".join(words), kind))
            words, kind = [], None
    if words:
        spans.append((" ".join(words), kind))
    return spans


class Tagger:
    def __init__(self, model_dir: str):
        from tensorflow import keras

        self.model = keras.models.load_model(Path(model_dir) / "model.keras")
        self.vocab = Vocabulary.load(Path(model_dir) / "vocab.json")
        self.use_casing = "casing" in [t.name.split(":")[0] for t in self.model.inputs]

    def tag(self, text: str) -> Tuple[List[str], List[str]]:
        tokens = tokenize(text)[: self.vocab.max_len]
        x = {"words": self.vocab.encode_words([tokens])}
        if self.use_casing:
            x["casing"] = self.vocab.encode_casing([tokens])
        pred = self.model.predict(x, verbose=0)[0].argmax(-1)[: len(tokens)]
        return tokens, [LABELS[i] for i in pred]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Find people, organisations, locations and other names in text.")
    ap.add_argument("text", help="sentence to analyse")
    ap.add_argument("--model", default="models/bilstm_casing", help="folder created by ner.train")
    args = ap.parse_args(argv)
    tokens, tags = Tagger(args.model).tag(args.text)
    for entity, kind in group_entities(tokens, tags):
        print(f"{kind:5s} {entity}")


if __name__ == "__main__":
    main()
