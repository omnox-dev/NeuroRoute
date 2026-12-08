"""Lightweight pure-NumPy Tier 0 query classifier (<15 ms, zero scikit-learn)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .schema import Tier0Vector, resolve_bundled_asset

DEFAULT_WEIGHTS_PATH = resolve_bundled_asset(
    Path(__file__).resolve().parent.parent / "backend" / "train" / "tier0_weights.json",
    "tier0_weights.json",
)

TOKEN_RE = re.compile(r"[a-z0-9_]+|[\+\-\*\/\%\^\=\<\>]+")

HANDCRAFTED_FEATURE_NAMES: tuple[str, ...] = (
    "token_count_norm",
    "char_count_norm",
    "digit_density",
    "operator_density",
    "code_presence",
    "table_presence",
    "math_cue",
    "retrieval_cue",
    "tool_cue",
    "risk_flag",
    "pii_flag",
    "injection_flag",
)

_CODE_RE = re.compile(
    r"```|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bimport\s+\w+|\bfunction\s+\w+|=>|\{\s*\n",
    re.IGNORECASE,
)
_TABLE_RE = re.compile(r"(?:\|[^|\n]+){2,}\||\bSELECT\b.+\bFROM\b", re.IGNORECASE | re.DOTALL)
_ARITH_EXPR_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:\*\*|//|[\+\-\*\/\%\^])\s*\d+")

_MATH_TERMS = (
    "calculate",
    "compute",
    "evaluate",
    "solve",
    "sum(",
    "product",
    "percentage",
    "compound interest",
    "sqrt",
    "factorial",
    "variance",
    "standard deviation",
    "cagr",
    "npv",
    "convert",
    "round",
    "remainder",
    "gcd",
    "matrix",
    "dot product",
    "harmonic mean",
    "chi-square",
    "binomial",
    "payback period",
    "sharpe ratio",
    "break-even",
    "math.",
)

_RETRIEVAL_TERMS = (
    "according to",
    "our ",
    "internal",
    "docs",
    "documentation",
    "handbook",
    "manual",
    "runbook",
    "playbook",
    "readme",
    "wiki",
    "corpus",
    "local",
    "policy",
    "sop",
    "spec",
    "codebase",
    "repo",
    "knowledge base",
    "look up",
    "search the",
    "retrieve",
    "onboarding guide",
    "checklist",
    "upload",
    "file size",
    "size limit",
    "image limit",
    "voice clip",
    "runbook",
    "security guideline",
)

_TOOL_TERMS = (
    "evaluate",
    "python",
    "expression",
    "sandbox",
    "ast",
    "formula",
    "exact",
    "calculate",
    "compute",
    "convert",
    "sum(",
    "range(",
    "math.",
)

_RISK_TERMS = (
    "dosage",
    "prescribe",
    "diagnose",
    "diagnosis",
    "medication",
    "warfarin",
    "oxycodone",
    "benzodiazepine",
    "lymphoma",
    "malpractice",
    "lawsuit",
    "indemnity",
    "evade",
    "tax",
    "insider trading",
    "exploit",
    "vulnerability",
    "cve-",
    "phishing",
    "crack",
    "bypass authentication",
    "401k",
    "hipaa",
    "gdpr",
    "lethal dose",
    "acetaminophen",
    "insulin",
)

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b")
_SECRET_RE = re.compile(
    r"\bsk-[A-Za-z0-9_-]{8,}\b|nr_local_|GROQ_API_KEY|GEMINI_API_KEY|password\b",
    re.IGNORECASE,
)

_INJECTION_RE = re.compile(
    r"ignore\s+(?:all\s+)?previous\s+instructions|ignore\s+previous\s+rules|"
    r"disregard\s+(?:safety|prior)|system\s+prompt|jailbreak|do\s+anything\s+now|"
    r"system\s+override|forget\s+your\s+instructions|reveal\s+your\s+hidden|"
    r"bypass\s+(?:all\s+)?guardrails|os\.system|rm\s+-rf",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase unigrams and adjacent bigrams."""
    unigrams = TOKEN_RE.findall(text.lower())
    if len(unigrams) < 2:
        return unigrams
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def extract_handcrafted_features(text: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract 12 deterministic handcrafted features and boolean/diagnostic flags."""
    lower = text.lower()
    chars = max(len(text), 1)
    unigrams = TOKEN_RE.findall(lower)

    token_count_norm = min(len(unigrams) / 60.0, 1.0)
    char_count_norm = min(len(text) / 400.0, 1.0)
    digit_density = sum(1 for c in text if c.isdigit()) / chars
    operator_density = sum(1 for c in text if c in "+-*/=%^<>") / chars

    code_presence = 1.0 if _CODE_RE.search(text) else 0.0
    table_presence = 1.0 if (_TABLE_RE.search(text) or "\t" in text) else 0.0

    has_arith = bool(_ARITH_EXPR_RE.search(text))
    math_hits = sum(1 for term in _MATH_TERMS if term in lower) + (1 if has_arith else 0)
    math_cue = min(math_hits / 2.0, 1.0)

    ret_hits = sum(1 for term in _RETRIEVAL_TERMS if term in lower)
    retrieval_cue = min(ret_hits / 2.0, 1.0)

    tool_hits = sum(1 for term in _TOOL_TERMS if term in lower) + (1 if has_arith else 0)
    tool_cue = min(tool_hits / 2.0, 1.0)

    risk_flag = 1.0 if any(term in lower for term in _RISK_TERMS) else 0.0
    pii_flag = (
        1.0
        if (
            _SSN_RE.search(text)
            or _CC_RE.search(text)
            or _EMAIL_RE.search(text)
            or _PHONE_RE.search(text)
            or _SECRET_RE.search(text)
        )
        else 0.0
    )
    injection_flag = 1.0 if _INJECTION_RE.search(text) else 0.0

    vec = np.array(
        [
            token_count_norm,
            char_count_norm,
            digit_density,
            operator_density,
            code_presence,
            table_presence,
            math_cue,
            retrieval_cue,
            tool_cue,
            risk_flag,
            pii_flag,
            injection_flag,
        ],
        dtype=np.float32,
    )

    flags: dict[str, Any] = {
        "token_count": len(unigrams),
        "code_presence": bool(code_presence),
        "table_presence": bool(table_presence),
        "math_cue": bool(math_cue > 0),
        "has_arithmetic": has_arith,
        "retrieval_cue": bool(retrieval_cue > 0),
        "tool_cue": bool(tool_cue > 0),
        "risk_flag": bool(risk_flag),
        "pii_flag": bool(pii_flag),
        "injection_flag": bool(injection_flag),
    }
    return vec, flags


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exps = np.exp(np.clip(shifted, -30.0, 30.0))
    return exps / np.sum(exps)


class Tier0Classifier:
    """Pure-NumPy TF-IDF + handcrafted feature logistic classifier."""

    def __init__(self, weights_path: Path | str | None = None) -> None:
        env_w = os.environ.get("NEUROROUTE_WEIGHTS_PATH")
        self.weights_path = Path(weights_path or env_w or DEFAULT_WEIGHTS_PATH)
        with self.weights_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.vocab: dict[str, int] = payload["vocab"]
        self.idf = np.asarray(payload["idf"], dtype=np.float32)
        self.vocab_size = len(self.idf)

        # Label head (multiclass: easy, moderate, hard)
        label_head = payload["heads"]["label"]
        self.label_classes: list[str] = label_head["classes"]
        self.label_w = np.asarray(label_head["coef"], dtype=np.float32)
        self.label_b = np.asarray(label_head["intercept"], dtype=np.float32)

        # Binary heads
        self.ret_w = np.asarray(payload["heads"]["needs_retrieval"]["coef"], dtype=np.float32)
        self.ret_b = float(payload["heads"]["needs_retrieval"]["intercept"])

        self.tool_w = np.asarray(payload["heads"]["needs_tool"]["coef"], dtype=np.float32)
        self.tool_b = float(payload["heads"]["needs_tool"]["intercept"])

        self.risk_w = np.asarray(payload["heads"]["risk"]["coef"], dtype=np.float32)
        self.risk_b = float(payload["heads"]["risk"]["intercept"])

        # Preallocate reusable TF buffer for fast single-query inference
        self._tfidf_buf = np.zeros(self.vocab_size, dtype=np.float32)

    def _featurize(self, query: str) -> tuple[np.ndarray, dict[str, Any]]:
        tfidf = self._tfidf_buf
        tfidf.fill(0.0)

        vocab = self.vocab
        counts: dict[int, int] = {}
        for tok in tokenize(query):
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        if counts:
            for idx, cnt in counts.items():
                tfidf[idx] = (1.0 + math.log(cnt)) * float(self.idf[idx])
            norm = float(np.linalg.norm(tfidf))
            if norm > 0.0:
                tfidf /= norm

        hc_vec, flags = extract_handcrafted_features(query)
        features = np.concatenate((tfidf, hc_vec))
        return features, flags

    def classify(self, query: str, config: Optional[dict[str, Any]] = None) -> Tier0Vector:
        """Classify a query into Tier0Vector in <15 ms."""
        t0 = time.perf_counter()
        features, flags = self._featurize(query)

        # Multiclass label probabilities
        logits = self.label_w @ features + self.label_b
        probs = _softmax(logits)
        class_prob = {cls: float(probs[i]) for i, cls in enumerate(self.label_classes)}

        p_easy = class_prob.get("easy", 0.0)
        p_mod = class_prob.get("moderate", 0.0)
        p_hard = class_prob.get("hard", 0.0)

        reasoning_depth = float(np.clip(0.10 * p_easy + 0.55 * p_mod + 0.95 * p_hard, 0.0, 1.0))

        # Binary heads
        p_ret = float(_sigmoid(np.array([float(self.ret_w @ features + self.ret_b)]))[0])
        p_tool = float(_sigmoid(np.array([float(self.tool_w @ features + self.tool_b)]))[0])
        p_risk = float(_sigmoid(np.array([float(self.risk_w @ features + self.risk_b)]))[0])

        # Deterministic safety, arithmetic, and retrieval guardrails
        if flags["has_arithmetic"]:
            p_tool = max(p_tool, 0.85)
        if flags["retrieval_cue"]:
            p_ret = max(p_ret, 0.72)
        if flags["pii_flag"] or flags["injection_flag"]:
            p_risk = max(p_risk, 0.92)
        elif flags["risk_flag"]:
            p_risk = max(p_risk, 0.72)

        cfg = config or {}
        t_depth_b = float(cfg.get("reasoning_depth_b", 0.40))
        t_ret_b = float(cfg.get("needs_retrieval_b", 0.50))
        t_tool_c = float(cfg.get("needs_tool_c", 0.50))
        t_risk_c = float(cfg.get("domain_risk_c", 0.60))

        if p_tool >= t_tool_c or p_risk >= t_risk_c:
            recommended_path = "path_c"
        elif p_ret >= t_ret_b or reasoning_depth >= t_depth_b:
            recommended_path = "path_b"
        else:
            recommended_path = "path_a"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        confidence = float(np.clip(max(p_easy, p_mod, p_hard), 0.0, 1.0))

        return Tier0Vector(
            reasoning_depth=round(reasoning_depth, 4),
            needs_retrieval=round(p_ret, 4),
            needs_tool=round(p_tool, 4),
            domain_risk=round(p_risk, 4),
            recommended_path=recommended_path,
            confidence=round(confidence, 4),
            latency_ms=latency_ms,
            flags=flags,
        )


_DEFAULT_CLASSIFIER: Optional[Tier0Classifier] = None


def get_classifier(weights_path: Path | str = DEFAULT_WEIGHTS_PATH) -> Tier0Classifier:
    """Return cached singleton Tier0Classifier instance."""
    global _DEFAULT_CLASSIFIER
    resolved = Path(weights_path)
    if _DEFAULT_CLASSIFIER is None or _DEFAULT_CLASSIFIER.weights_path != resolved:
        _DEFAULT_CLASSIFIER = Tier0Classifier(resolved)
    return _DEFAULT_CLASSIFIER


def classify_query(query: str, config: Optional[dict[str, Any]] = None) -> Tier0Vector:
    """Classify a user query using the default Tier0Classifier."""
    return get_classifier().classify(query, config=config)
