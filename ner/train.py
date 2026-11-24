"""Train and evaluate the tagger: ``python -m ner.train --out models/casing``.

Entity-level precision, recall and F1 are computed with seqeval, the standard CoNLL metric.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .data import LABELS, load_conll2003
from .embeddings import embedding_matrix, train_skipgram
from .features import Vocabulary
from .model import build_tagger


def decode(pred: np.ndarray, words: np.ndarray, gold: list) -> tuple:
    true_tags, pred_tags = [], []
    for p, w, g in zip(pred, words, gold):
        n = int((w != 0).sum())
        true_tags.append([LABELS[t] for t in g[:n]])
        pred_tags.append([LABELS[t] for t in p[:n]])
    return true_tags, pred_tags


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Train the BiLSTM named entity recogniser on CoNLL-2003.")
    ap.add_argument("--out", default="models/bilstm_casing", help="folder for the model, vocabulary and metrics")
    ap.add_argument("--no-casing", action="store_true", help="train the original words-only model")
    ap.add_argument("--embed-dim", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0, help="limit CPU threads (0 = TensorFlow default)")
    args = ap.parse_args(argv)

    import tensorflow as tf
    if args.threads:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    use_casing = not args.no_casing
    start = time.time()

    data = load_conll2003()
    train_s, train_y = data["train"]
    vocab = Vocabulary.build(train_s, args.max_len)
    w2v = train_skipgram(train_s, dim=args.embed_dim, seed=args.seed)
    emb = embedding_matrix(w2v, vocab, args.embed_dim)

    def inputs(split):
        s, _ = data[split]
        x = {"words": vocab.encode_words(s)}
        if use_casing:
            x["casing"] = vocab.encode_casing(s)
        return x

    model = build_tagger(emb, args.max_len, use_casing=use_casing)
    history = model.fit(inputs("train"), vocab.encode_labels(train_y),
                        validation_data=(inputs("validation"), vocab.encode_labels(data["validation"][1])),
                        batch_size=args.batch_size, epochs=args.epochs, verbose=2,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                                    restore_best_weights=True)])

    x_test = inputs("test")
    pred = model.predict(x_test, verbose=0).argmax(-1)
    true_tags, pred_tags = decode(pred, x_test["words"], data["test"][1])
    metrics = {
        "model": model.name, "use_casing": use_casing,
        "test_entity_f1": float(f1_score(true_tags, pred_tags)),
        "test_entity_precision": float(precision_score(true_tags, pred_tags)),
        "test_entity_recall": float(recall_score(true_tags, pred_tags)),
        "epochs_run": len(history.history["loss"]),
        "vocabulary_size": len(vocab),
        "parameters": int(model.count_params()),
        "minutes": round((time.time() - start) / 60, 1),
        "nearest_to_london": [w for w, _ in w2v.wv.most_similar("london", topn=5)],
    }
    model.save(out / "model.keras")
    vocab.save(out / "vocab.json")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in history.history.items()},
                                                 indent=2), encoding="utf-8")
    (out / "classification_report.txt").write_text(classification_report(true_tags, pred_tags, digits=3),
                                                   encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
