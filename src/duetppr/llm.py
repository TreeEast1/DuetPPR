"""LLM wrapper — same OpenAI-compatible client + offline stub used in TraceRAG,
but tailored to DuetPPR: the offline stub returns plausible NER lists so the
indexing path produces non-empty entity sets even without an API key."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI  # type: ignore
    _HAS_OPENAI = True
except Exception:  # pragma: no cover
    _HAS_OPENAI = False


@dataclass
class LLMResponse:
    text: str
    raw: Optional[dict] = None
    latency_s: float = 0.0


class LLMClient:
    def __init__(self, model="gpt-4o-mini", base_url=None,
                 api_key_env="OPENAI_API_KEY", temperature=0.0, max_tokens=1024):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = os.environ.get(api_key_env, "").strip()
        self.online = bool(api_key) and _HAS_OPENAI
        if self.online:
            self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
            logger.info("LLMClient online: model=%s base_url=%s", model, base_url or "default")
        else:
            self.client = None
            logger.warning("LLMClient OFFLINE — using heuristic NER stub. "
                           "Outputs are NOT semantically meaningful, only structurally valid.")

    def chat(self, system: str, user: str) -> LLMResponse:
        t0 = time.time()
        if not self.online:
            return LLMResponse(text=self._stub(system, user), latency_s=time.time() - t0)
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            text = r.choices[0].message.content or ""
            return LLMResponse(text=text, raw=r.model_dump() if hasattr(r, "model_dump") else None,
                               latency_s=time.time() - t0)
        except Exception as e:  # pragma: no cover
            logger.error("LLM call failed: %s — falling back to stub", e)
            return LLMResponse(text=self._stub(system, user), latency_s=time.time() - t0)

    # Heuristic NER + triple stub. Picks Capitalized-Word sequences as entities,
    # builds dummy SVO triples between adjacent entities. Decent enough for the
    # cross-graph linker / joint PPR plumbing to be exercised offline.
    _CAP_RE = re.compile(r"\b[A-Z][A-Za-z][A-Za-z0-9'\-]+(?:\s+[A-Z][A-Za-z][A-Za-z0-9'\-]+){0,3}")

    def _stub(self, system: str, user: str) -> str:
        s = (system or "").lower()
        if "json" in s and ("entit" in s or "triple" in s or "ner" in s):
            ents = list({m.group(0) for m in self._CAP_RE.finditer(user)})
            ents = ents[:12]
            triples = []
            for i in range(len(ents) - 1):
                triples.append({"s": ents[i], "p": "related_to", "o": ents[i + 1]})
            obj = {"entities": ents, "triples": triples}
            return json.dumps(obj, ensure_ascii=False)
        if "json" in s and "answer" in s:
            return json.dumps({"answer": user[:200], "confidence": 0.0}, ensure_ascii=False)
        return user[:200]
