"""Offline training script for Tier 0 classifier -> exports tier0_weights.json (<500 KB)."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from neuroroute.tier0 import HANDCRAFTED_FEATURE_NAMES, extract_handcrafted_features, tokenize

DATA_PATH = BACKEND_DIR / "data" / "train.csv"
WEIGHTS_PATH = BACKEND_DIR / "train" / "tier0_weights.json"
MAX_VOCAB = 500
MIN_DF = 2


def load_dataset(path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    texts: list[str] = []
    labels: list[str] = []
    needs_ret: list[int] = []
    needs_tool: list[int] = []
    risks: list[int] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"].strip())
            needs_ret.append(int(row["needs_retrieval"]))
            needs_tool.append(int(row["needs_tool"]))
            risks.append(int(row["risk"]))

    return (
        texts,
        labels,
        np.asarray(needs_ret, dtype=np.int32),
        np.asarray(needs_tool, dtype=np.int32),
        np.asarray(risks, dtype=np.int32),
    )


def build_vocab_and_idf(texts: list[str], max_vocab: int = MAX_VOCAB, min_df: int = MIN_DF) -> tuple[dict[str, int], np.ndarray]:
    df_counter: Counter[str] = Counter()
    for text in texts:
        df_counter.update(set(tokenize(text)))

    eligible = [(tok, df) for tok, df in df_counter.items() if df >= min_df]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = eligible[:max_vocab]

    vocab = {tok: idx for idx, (tok, _) in enumerate(selected)}
    n_docs = len(texts)
    idf = np.array(
        [math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in selected],
        dtype=np.float32,
    )
    return vocab, idf


def featurize_batch(texts: list[str], vocab: dict[str, int], idf: np.ndarray) -> np.ndarray:
    n_docs = len(texts)
    v_size = len(vocab)
    hc_dim = len(HANDCRAFTED_FEATURE_NAMES)
    X = np.zeros((n_docs, v_size + hc_dim), dtype=np.float32)

    for row_idx, text in enumerate(texts):
        counts: Counter[int] = Counter()
        for tok in tokenize(text):
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] += 1
        if counts:
            tfidf = np.zeros(v_size, dtype=np.float32)
            for idx, cnt in counts.items():
                tfidf[idx] = (1.0 + math.log(cnt)) * float(idf[idx])
            norm = float(np.linalg.norm(tfidf))
            if norm > 0.0:
                tfidf /= norm
            X[row_idx, :v_size] = tfidf

        hc_vec, _ = extract_handcrafted_features(text)
        X[row_idx, v_size:] = hc_vec

    return X


def _round_nested(arr: np.ndarray, decimals: int = 5) -> list:
    return np.round(arr.astype(np.float64), decimals).tolist()


def main() -> None:
    texts, labels, y_ret, y_tool, y_risk = load_dataset(DATA_PATH)
    print(f"Loaded {len(texts)} training queries from {DATA_PATH}")

    indices = np.arange(len(texts))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=labels
    )

    train_texts = [texts[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]

    vocab, idf = build_vocab_and_idf(train_texts)
    X_train = featurize_batch(train_texts, vocab, idf)
    X_val = featurize_batch(val_texts, vocab, idf)

    y_label_arr = np.asarray(labels)
    clf_label = LogisticRegression(C=3.0, max_iter=1000, random_state=42)
    clf_label.fit(X_train, y_label_arr[train_idx])
    val_pred_label = clf_label.predict(X_val)
    print(f"[label] val accuracy: {accuracy_score(y_label_arr[val_idx], val_pred_label):.4f}")
    print(f"[label] confusion matrix (easy, hard, moderate):\n{confusion_matrix(y_label_arr[val_idx], val_pred_label, labels=['easy', 'moderate', 'hard'])}")

    for name, y_target in [("needs_retrieval", y_ret), ("needs_tool", y_tool), ("risk", y_risk)]:
        clf_bin = LogisticRegression(C=3.0, max_iter=1000, random_state=42)
        clf_bin.fit(X_train, y_target[train_idx])
        pred = clf_bin.predict(X_val)
        print(f"[{name}] val accuracy: {accuracy_score(y_target[val_idx], pred):.4f}")

    # Refit on 100% of data for final portable weights
    full_vocab, full_idf = build_vocab_and_idf(texts)
    X_full = featurize_batch(texts, full_vocab, full_idf)

    final_label = LogisticRegression(C=3.0, max_iter=1000, random_state=42).fit(X_full, y_label_arr)
    final_ret = LogisticRegression(C=3.0, max_iter=1000, random_state=42).fit(X_full, y_ret)
    final_tool = LogisticRegression(C=3.0, max_iter=1000, random_state=42).fit(X_full, y_tool)
    final_risk = LogisticRegression(C=3.0, max_iter=1000, random_state=42).fit(X_full, y_risk)

    payload = {
        "version": "1.0",
        "vocab": full_vocab,
        "idf": _round_nested(full_idf),
        "handcrafted_features": list(HANDCRAFTED_FEATURE_NAMES),
        "heads": {
            "label": {
                "classes": final_label.classes_.tolist(),
                "coef": _round_nested(final_label.coef_),
                "intercept": _round_nested(final_label.intercept_),
            },
            "needs_retrieval": {
                "coef": _round_nested(final_ret.coef_[0]),
                "intercept": round(float(final_ret.intercept_[0]), 5),
            },
            "needs_tool": {
                "coef": _round_nested(final_tool.coef_[0]),
                "intercept": round(float(final_tool.intercept_[0]), 5),
            },
            "risk": {
                "coef": _round_nested(final_risk.coef_[0]),
                "intercept": round(float(final_risk.intercept_[0]), 5),
            },
        },
    }

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with WEIGHTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = WEIGHTS_PATH.stat().st_size / 1024.0
    print(f"Exported weights to {WEIGHTS_PATH} ({size_kb:.1f} KB, vocab={len(full_vocab)})")
    if size_kb >= 500.0:
        raise RuntimeError(f"Weights file too large: {size_kb:.1f} KB >= 500 KB")


if __name__ == "__main__":
    main()
