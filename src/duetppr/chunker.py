"""Same sentence-pack chunker as TraceRAG."""
from __future__ import annotations

import re
from typing import List, Tuple

_SENT = re.compile(r"(?<=[.!?。！？])\s+")


def split_sentences(text: str) -> List[str]:
    text = (text or "").strip()
    return [p.strip() for p in _SENT.split(text) if p.strip()]


def chunk_document(text: str, chunk_size_tokens=256, chunk_overlap_tokens=32):
    sents = split_sentences(text)
    if not sents:
        return []
    chunks, cur, cur_tok = [], [], 0
    for s in sents:
        n = max(1, len(s.split()))
        if cur and cur_tok + n > chunk_size_tokens:
            chunks.append(" ".join(cur))
            tail, t_tok = [], 0
            for prev in reversed(cur):
                pt = len(prev.split())
                if t_tok + pt > chunk_overlap_tokens: break
                tail.insert(0, prev); t_tok += pt
            cur, cur_tok = tail[:], t_tok
        cur.append(s); cur_tok += n
    if cur: chunks.append(" ".join(cur))
    return list(enumerate(chunks))
