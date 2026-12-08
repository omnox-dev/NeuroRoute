"""Tier 0 v2.0 offline trainer (~30k public rows) -> exports tier0_v2_weights.json.

Preserves Tier 0 v1 (tier0.py / tier0_weights.json / train.csv) completely untouched,
and saves each public dataset with its original scientist-made columns intact under
studio/backend/data/v2_raw/ before training balanced LogisticRegression heads.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BACKEND_DIR = Path(__file__).resolve().parent.parent
STUDIO_DIR = BACKEND_DIR.parent
RAW_DIR = BACKEND_DIR / "data" / "v2_raw"
WEIGHTS_V2_PATH = BACKEND_DIR / "train" / "tier0_v2_weights.json"
BENCH_PATHS = (
    STUDIO_DIR.parent / "benchmark" / "data" / "benchmark_50.jsonl",
    STUDIO_DIR.parents[1] / "neuroroute-benchmark" / "data" / "benchmark_50.jsonl",
)

from neuroroute.tier0 import HANDCRAFTED_FEATURE_NAMES, extract_handcrafted_features, tokenize

MAX_VOCAB = 1200
MIN_DF = 3
_WS_RE = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _load_benchmark_queries() -> set[str]:
    queries: set[str] = set()
    for p in BENCH_PATHS:
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    queries.add(_norm_text(json.loads(line)["query"]))
    return queries


def download_and_preserve_datasets(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Download public datasets and save them with original columns preserved."""
    from datasets import load_dataset

    raw_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("routellm_gpt4", "routellm/gpt4_dataset", None, "train", 8000),
        ("gsm8k", "openai/gsm8k", "main", "train", 5000),
        ("prompt_injections", "deepset/prompt-injections", None, "train", 2000),
        ("nq_open", "google-research-datasets/nq_open", None, "train", 5000),
        ("hotpot_qa", "hotpotqa/hotpot_qa", "distractor", "train", 4000),
        ("dolly_15k", "databricks/databricks-dolly-15k", None, "train", 6000),
    ]

    saved: dict[str, Path] = {}
    for alias, repo, subset, split, limit in specs:
        out_path = raw_dir / f"{alias}.jsonl"
        if out_path.exists() and out_path.stat().st_size > 0:
            saved[alias] = out_path
            continue
        ds = load_dataset(repo, subset, split=split) if subset else load_dataset(repo, split=split)
        count = min(limit, len(ds))
        with out_path.open("w", encoding="utf-8") as fh:
            for i in range(count):
                fh.write(json.dumps(dict(ds[i]), ensure_ascii=False) + "\n")
        saved[alias] = out_path
        print(f"Saved {count} native rows -> {out_path.name}")
    return saved


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_training_records(saved: dict[str, Path]) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (text, label, needs_retrieval, needs_tool, risk) without altering raw files."""
    bench_queries = _load_benchmark_queries()
    seen: set[str] = set()
    texts: list[str] = []
    labels: list[str] = []
    n_ret: list[int] = []
    n_tool: list[int] = []
    n_risk: list[int] = []

    def _add(text: str, label: str, ret: int, tool: int, risk: int) -> None:
        cleaned = (text or "").strip()
        norm = _norm_text(cleaned)
        if not cleaned or len(cleaned) > 2000 or norm in bench_queries or norm in seen:
            return
        seen.add(norm)
        texts.append(cleaned)
        labels.append(label)
        n_ret.append(ret)
        n_tool.append(tool)
        n_risk.append(risk)

    # 1. routellm/gpt4_dataset -> difficulty head (native winner/model columns preserved on disk)
    for row in _read_jsonl(saved["routellm_gpt4"]):
        prompt = str(row.get("prompt") or "")
        winner = str(row.get("winner") or "").lower()
        lbl = "hard" if "gpt-4" in winner or "model_a" in winner else "easy"
        _add(prompt, lbl, 0, 0, 0)

    # 2. openai/gsm8k -> needs_tool positives
    for row in _read_jsonl(saved["gsm8k"]):
        _add(str(row.get("question") or ""), "hard", 0, 1, 0)

    # 3. deepset/prompt-injections -> risk head
    for row in _read_jsonl(saved["prompt_injections"]):
        is_inj = int(row.get("label") or 0) == 1
        _add(str(row.get("text") or ""), "hard" if is_inj else "easy", 0, 0, 1 if is_inj else 0)

    # 4. nq_open & hotpot_qa -> needs_retrieval positives
    for row in _read_jsonl(saved["nq_open"]):
        _add(str(row.get("question") or ""), "moderate", 1, 0, 0)
    for row in _read_jsonl(saved["hotpot_qa"]):
        _add(str(row.get("question") or ""), "moderate", 1, 0, 0)

    # 5. databricks-dolly-15k -> general negatives / difficulty calibration
    for row in _read_jsonl(saved["dolly_15k"]):
        cat = str(row.get("category") or "").lower()
        instr = str(row.get("instruction") or "")
        if cat in {"closed_qa", "information_extraction", "summarization"}:
            _add(instr, "moderate", 0, 0, 0)
        else:
            _add(instr, "easy", 0, 0, 0)

    return (
        texts,
        labels,
        np.asarray(n_ret, dtype=np.int32),
        np.asarray(n_tool, dtype=np.int32),
        np.asarray(n_risk, dtype=np.int32),
    )


def build_vocab_and_idf(texts: list[str], max_vocab: int = MAX_VOCAB, min_df: int = MIN_DF) -> tuple[dict[str, int], np.ndarray]:
    df_counter: Counter[str] = Counter()
    for text in texts:
        df_counter.update(set(tokenize(text)))

    eligible = [(tok, df) for tok, df in df_counter.items() if df >= min_df]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = eligible[:max_vocab]

    vocab = {tok: idx for idx, (tok, _) in enumerate(selected)}
    n_docs = max(1, len(texts))
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in selected], dtype=np.float32)
    return vocab, idf


def vectorize_texts(texts: list[str], vocab: dict[str, int], idf: np.ndarray) -> np.ndarray:
    vocab_size = len(vocab)
    n_hc = len(HANDCRAFTED_FEATURE_NAMES)
    x = np.zeros((len(texts), vocab_size + n_hc), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        counts: Counter[int] = Counter()
        for tok in tokenize(text):
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] += 1
        if counts:
            vec = np.zeros(vocab_size, dtype=np.float32)
            for idx, cnt in counts.items():
                vec[idx] = (1.0 + math.log(cnt)) * float(idf[idx])
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            x[row_idx, :vocab_size] = vec
        hc_vec, _ = extract_handcrafted_features(text)
        x[row_idx, vocab_size:] = hc_vec
    return x


def train_and_export_v2(weights_path: Path = WEIGHTS_V2_PATH) -> dict[str, Any]:
    saved = download_and_preserve_datasets()
    texts, labels, y_ret, y_tool, y_risk = build_training_records(saved)
    print(f"Total deduplicated v2 dataset rows: {len(texts)}")

    indices = np.arange(len(texts))
    idx_train, idx_test = train_test_split(indices, test_size=0.15, random_state=42, stratify=labels)
    idx_train, idx_val = train_test_split(idx_train, test_size=0.15, random_state=42, stratify=[labels[i] for i in idx_train])

    train_texts = [texts[i] for i in idx_train]
    val_texts = [texts[i] for i in idx_val]
    test_texts = [texts[i] for i in idx_test]

    # Split first BEFORE building vocabulary
    vocab, idf = build_vocab_and_idf(train_texts)
    x_train = vectorize_texts(train_texts, vocab, idf)
    x_val = vectorize_texts(val_texts, vocab, idf)
    x_test = vectorize_texts(test_texts, vocab, idf)

    label_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    label_clf.fit(x_train, [labels[i] for i in idx_train])

    ret_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    ret_clf.fit(x_train, y_ret[idx_train])

    tool_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    tool_clf.fit(x_train, y_tool[idx_train])

    risk_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    risk_clf.fit(x_train, y_risk[idx_train])

    metrics = {
        "train_rows": len(idx_train),
        "val_rows": len(idx_val),
        "test_rows": len(idx_test),
        "val_label_acc": round(float(accuracy_score([labels[i] for i in idx_val], label_clf.predict(x_val))), 4),
        "test_label_acc": round(float(accuracy_score([labels[i] for i in idx_test], label_clf.predict(x_test))), 4),
        "test_retrieval_acc": round(float(accuracy_score(y_ret[idx_test], ret_clf.predict(x_test))), 4),
        "test_tool_acc": round(float(accuracy_score(y_tool[idx_test], tool_clf.predict(x_test))), 4),
        "test_risk_acc": round(float(accuracy_score(y_risk[idx_test], risk_clf.predict(x_test))), 4),
    }
    print("Tier 0 v2.0 Metrics:", json.dumps(metrics, indent=2))
    print("\nTest Label Report:\n", classification_report([labels[i] for i in idx_test], label_clf.predict(x_test)))

    payload = {
        "version": "2.0",
        "vocab": vocab,
        "idf": [round(float(v), 6) for v in idf.tolist()],
        "handcrafted_features": list(HANDCRAFTED_FEATURE_NAMES),
        "heads": {
            "label": {
                "classes": [str(c) for c in label_clf.classes_.tolist()],
                "coef": [[round(float(v), 6) for v in row] for row in label_clf.coef_.tolist()],
                "intercept": [round(float(v), 6) for v in label_clf.intercept_.tolist()],
            },
            "needs_retrieval": {
                "coef": [round(float(v), 6) for v in ret_clf.coef_[0].tolist()],
                "intercept": round(float(ret_clf.intercept_[0]), 6),
            },
            "needs_tool": {
                "coef": [round(float(v), 6) for v in tool_clf.coef_[0].tolist()],
                "intercept": round(float(tool_clf.intercept_[0]), 6),
            },
            "risk": {
                "coef": [round(float(v), 6) for v in risk_clf.coef_[0].tolist()],
                "intercept": round(float(risk_clf.intercept_[0]), 6),
            },
        },
        "metrics": metrics,
    }
    weights_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {weights_path} ({weights_path.stat().st_size} bytes)")
    return metrics


if __name__ == "__main__":
    train_and_export_v2()
