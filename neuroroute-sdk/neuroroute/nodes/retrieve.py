"""BM25 local corpus retrieval node for NeuroRoute."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from rank_bm25 import BM25Okapi  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-Python fallback if rank-bm25 is absent
    class BM25Okapi:  # type: ignore[no-redef]
        """Minimal Okapi BM25 implementation matching rank_bm25.BM25Okapi.get_scores."""

        def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
            self.k1 = k1
            self.b = b
            self.corpus_size = len(corpus)
            self.doc_freqs: list[Counter[str]] = []
            self.doc_len: list[int] = []
            df: Counter[str] = Counter()
            for doc in corpus:
                freqs = Counter(doc)
                self.doc_freqs.append(freqs)
                self.doc_len.append(len(doc))
                for term in freqs:
                    df[term] += 1
            self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 0.0
            self.idf: dict[str, float] = {
                term: math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
                for term, freq in df.items()
            }

        def get_scores(self, query: list[str]) -> list[float]:
            scores = [0.0] * self.corpus_size
            if self.corpus_size == 0 or self.avgdl == 0.0:
                return scores
            for idx, freqs in enumerate(self.doc_freqs):
                dl = self.doc_len[idx]
                denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score = 0.0
                for term in query:
                    if term not in freqs:
                        continue
                    tf = freqs[term]
                    idf = max(0.0, self.idf.get(term, 0.0))
                    score += idf * (tf * (self.k1 + 1.0)) / (tf + denom_base)
                scores[idx] = score
            return scores

from ..schema import resolve_bundled_asset

_TOKEN_RE = re.compile(r"\w+")
_DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[3] / "benchmark" / "data" / "corpus"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _chunk_text(text: str, source: str, max_chars: int = 600) -> list[dict[str, str]]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[dict[str, str]] = []
    buf = ""
    for para in paragraphs:
        if buf and len(buf) + len(para) + 2 > max_chars:
            chunks.append({"source": source, "text": buf})
            buf = para
        else:
            buf = f"{buf}\n\n{para}".strip() if buf else para
    if buf:
        chunks.append({"source": source, "text": buf})
    return chunks


class LocalBM25Retriever:
    """In-memory BM25 index over local markdown/text documents."""

    def __init__(self, corpus_dir: Path | str | None = None) -> None:
        env_dir = os.environ.get("NEUROROUTE_CORPUS_DIR")
        self.corpus_dir = Path(corpus_dir or env_dir or _DEFAULT_CORPUS_DIR)
        self._chunks: list[dict[str, str]] = []
        self._bm25: BM25Okapi | None = None
        self._loaded = False

    def load(self, force: bool = False) -> None:
        if self._loaded and not force:
            return
        self._chunks = []
        self._bm25 = None
        if self.corpus_dir.exists() and self.corpus_dir.is_dir():
            for path in sorted(self.corpus_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                    try:
                        content = path.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    rel = str(path.relative_to(self.corpus_dir)).replace("\\", "/")
                    self._chunks.extend(_chunk_text(content, source=rel))

        if self._chunks:
            tokenized = [_tokenize(c["text"]) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized)
        self._loaded = True

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        self.load()
        if not self._bm25 or not self._chunks:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[: max(1, top_k)]
        results: list[dict[str, Any]] = []
        for idx, score in ranked:
            if float(score) <= 0.0 and results:
                continue
            chunk = self._chunks[idx]
            results.append(
                {
                    "source": chunk["source"],
                    "score": round(float(score), 4),
                    "text": chunk["text"],
                }
            )
        return results


DEFAULT_RETRIEVER = LocalBM25Retriever()


async def run_retrieve(
    query: str,
    config: dict[str, Any] | None = None,
    retriever: LocalBM25Retriever | None = None,
) -> dict[str, Any]:
    """Retrieve top-k relevant local document chunks via BM25."""
    cfg = config or {}
    top_k = int(cfg.get("top_k", 3))
    corpus_dir = cfg.get("corpus_dir")
    ret = LocalBM25Retriever(corpus_dir) if corpus_dir else (retriever or DEFAULT_RETRIEVER)
    docs = ret.search(query, top_k=top_k)
    context = "\n\n".join(
        f"[{d['source']} | score={d['score']}]\n{d['text']}" for d in docs
    )
    return {
        "documents": docs,
        "top_k": top_k,
        "context": context,
        "when": "always",
    }
