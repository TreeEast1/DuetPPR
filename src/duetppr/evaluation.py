"""QA metrics."""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Sequence


def _norm(s):
    s = (s or "").lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return re.sub(r"\s+", " ", s).strip()


def exact_match(pred, golds):
    p = _norm(pred); return float(any(p == _norm(g) for g in golds))


def token_f1(pred, golds):
    if not golds: return 0.0
    p = _norm(pred).split()
    best = 0.0
    for g in golds:
        gt = _norm(g).split()
        if not p or not gt:
            best = max(best, 1.0 if not p and not gt else 0.0); continue
        c = Counter(p) & Counter(gt); n = sum(c.values())
        if n == 0: continue
        prec, rec = n / len(p), n / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def recall_at_k(retrieved_doc_ids: Sequence[str], gold_doc_ids: Iterable[str], k: int):
    gold = set(gold_doc_ids)
    if not gold: return 0.0
    return len(set(list(retrieved_doc_ids)[:k]) & gold) / len(gold)
