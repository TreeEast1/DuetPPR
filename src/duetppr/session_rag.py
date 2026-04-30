"""
DuetPPR — top-level multi-turn RAG.

Per-session loop:
  ┌─────────────────────────── new question q_t ──────────────────────────┐
  │ 1) extract query entities (LLM NER on q_t)                            │
  │ 2) embed q_t; embed each query entity                                 │
  │ 3) match query entities to main-graph entities via embedding NN       │
  │    (this is the SAME mechanism as HippoRAG seed selection)            │
  │ 4) run JOINT PPR on the main graph:                                   │
  │      seeds = (1-α) * query_entity_seeds                               │
  │            +    α  * smallgraph_lift_seeds   (after EntityLinker)     │
  │ 5) extract top-K chunks from PPR scores → answer                      │
  │ 6) update SmallGraph with the new (q, answer, entities, claims)       │
  │ 7) re-run linker on any newly-introduced small-graph entities         │
  └────────────────────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import DuetPPRConfig
from .embeddings import Embedder
from .joint_ppr import joint_personalized_pagerank
from .linker import EntityLinker, LinkResult, derive_cross_graph_seeds
from .llm import LLMClient
from .main_graph import (MainGraph, build_main_graph, extract_query_entities,
                         normalize_entity)
from .small_graph import SmallGraph

logger = logging.getLogger(__name__)


ANSWER_SYS = """You are a precise question-answering model.

You will receive EVIDENCE (the only source of truth) and an optional USER \
CONTEXT block summarising the user's prior session activity. USER CONTEXT is \
for personalisation and disambiguation — NEVER cite it as a fact. If it \
conflicts with EVIDENCE, trust EVIDENCE.

Return STRICT JSON: {"answer": "...", "confidence": 0.0-1.0, "cited_chunks": [chunk_id, ...]}."""

ANSWER_USR = """EVIDENCE (authoritative):
{evidence_block}

{user_context_block}

QUESTION: {question}

Return JSON now."""


@dataclass
class TurnResult:
    question: str
    answer: str
    confidence: float = 0.0
    cited_chunks: List[str] = field(default_factory=list)
    retrieved_chunks: List[Tuple[str, float]] = field(default_factory=list)
    retrieved_doc_ids: List[str] = field(default_factory=list)
    query_entities: List[str] = field(default_factory=list)
    cross_graph_seed_count: int = 0
    cross_graph_alpha_used: float = 0.0
    new_links: List[LinkResult] = field(default_factory=list)


def _strip_json(t):
    if not t: return ""
    m = re.search(r"```(?:json)?\s*([\s\S]+?)```", t, re.IGNORECASE)
    if m: t = m.group(1)
    m = re.search(r"\{[\s\S]*\}", t)
    if m: t = m.group(0)
    t = re.sub(r",\s*}", "}", t); t = re.sub(r",\s*]", "]", t)
    return t.strip()


def _safe_json(t, default=None):
    try: return json.loads(_strip_json(t))
    except Exception: return default if default is not None else {}


# --------------------------------------------------------------------- #
# Helpers: format USER CONTEXT block
# --------------------------------------------------------------------- #

def _format_user_context(small: SmallGraph, max_items: int = 6) -> str:
    if small is None or small.num_nodes() == 0:
        return ""
    # Top entities by hit_count
    ents = sorted(
        [(small.node(k).content, small.node(k).hit_count, small.degree(k))
         for k in small.keys_by_type("entity")],
        key=lambda x: (-x[2], -x[1]),
    )[:max_items]
    claims = [small.node(k).content for k in small.keys_by_type("claim")][-max_items:]
    if not ents and not claims:
        return ""
    lines = ["USER CONTEXT (prior session activity — do NOT cite as facts):"]
    if ents:
        lines.append("  Recurring focus: " +
                     ", ".join(f"{n} (deg={d}, hits={h})" for (n, h, d) in ents))
    if claims:
        lines.append("  Earlier you concluded:")
        for c in claims[-3:]:
            lines.append(f"    - {c}")
    return "\n".join(lines)


# --------------------------------------------------------------------- #
# Top-level orchestrator
# --------------------------------------------------------------------- #

class DuetPPR:
    def __init__(self, config: Optional[DuetPPRConfig] = None,
                 llm: Optional[LLMClient] = None,
                 embedder: Optional[Embedder] = None):
        self.cfg = config or DuetPPRConfig()
        self.llm = llm or LLMClient(
            model=self.cfg.llm_model, base_url=self.cfg.llm_base_url,
            api_key_env=self.cfg.llm_api_key_env,
            temperature=self.cfg.llm_temperature, max_tokens=self.cfg.llm_max_tokens,
        )
        self.embedder = embedder or Embedder(
            model_name=self.cfg.embedding_model,
            device=self.cfg.embedding_device,
            batch_size=self.cfg.embedding_batch_size,
        )
        self.main: Optional[MainGraph] = None
        self.linker = EntityLinker(
            link_cosine_threshold=self.cfg.link_cosine_threshold,
            link_fuzzy_threshold=self.cfg.link_fuzzy_threshold,
            link_use_acronym=self.cfg.link_use_acronym,
            link_top_k_candidates=self.cfg.link_top_k_candidates,
        )

    # ------------------------------------------------------------------ #
    # Indexing
    # ------------------------------------------------------------------ #
    def index(self, documents: List[Dict[str, str]]):
        self.main = build_main_graph(
            documents, self.llm, self.embedder,
            chunk_size_tokens=self.cfg.chunk_size_tokens,
            chunk_overlap_tokens=self.cfg.chunk_overlap_tokens,
            main_synonymy_threshold=self.cfg.main_synonymy_threshold,
        )
        os.makedirs(self.cfg.main_storage_dir, exist_ok=True)
        self.main.save(self.cfg.main_storage_dir)
        return self.main.stats()

    def load(self) -> bool:
        m = MainGraph.load(self.cfg.main_storage_dir)
        if m is None: return False
        self.main = m
        return True

    # ------------------------------------------------------------------ #
    # Session
    # ------------------------------------------------------------------ #
    def open_session(self, session_id: str) -> SmallGraph:
        sdir = os.path.join(self.cfg.session_storage_dir, session_id)
        return SmallGraph.load(session_id, sdir)

    # ------------------------------------------------------------------ #
    # Per-turn retrieval & answer
    # ------------------------------------------------------------------ #
    def _query_seed_weights(self, query_entities: List[str]) -> Dict[str, float]:
        """Project query entities to main-graph entity keys via name match +
        embedding NN with synonymy backstop. Returns a normalised seed dict."""
        if self.main is None or self.main.num_entities() == 0:
            return {}
        seeds: Dict[str, float] = {}
        # 1) exact / fuzzy name match first (cheap & precise)
        names_norm = {normalize_entity(n): k for n, k in zip(self.main.entity_names, self.main.entity_keys)}
        for qe in query_entities:
            k = names_norm.get(normalize_entity(qe))
            if k is not None:
                seeds[k] = seeds.get(k, 0.0) + 1.0
        # 2) embedding-NN backoff for un-matched query entities
        unmatched = [qe for qe in query_entities if normalize_entity(qe) not in names_norm]
        if unmatched:
            qe_emb = self.embedder.encode(unmatched)
            sims = qe_emb @ self.main.entity_emb.T  # (U, E)
            for i, qe in enumerate(unmatched):
                row = sims[i]
                top = int(np.argmax(row))
                if float(row[top]) >= self.cfg.main_synonymy_threshold:
                    k = self.main.entity_keys[top]
                    seeds[k] = seeds.get(k, 0.0) + 0.5  # backoff weight
        s = sum(seeds.values())
        if s > 0:
            seeds = {k: v / s for k, v in seeds.items()}
        return seeds

    def _ingest_turn_into_small_graph(
        self, small: SmallGraph, question: str, answer: str,
        query_entities: List[str], retrieved_chunks: List[Tuple[str, float]],
    ) -> List[str]:
        """Add (q, claim, entities) into small graph & return new entity keys."""
        if not self.cfg.use_small_graph: return []
        q_key = small.upsert_node("question", question)
        small.register_turn(q_key)
        # Claim = first sentence of the answer (cheap heuristic)
        first = re.split(r"(?<=[.!?。！？])\s+", (answer or "").strip())[0].strip()
        claim_key = ""
        if first:
            claim_key = small.upsert_node("claim", first)
        # Entities: use query entities + entities we can NER from the answer.
        all_ents = list(query_entities or [])
        ent_resp = self.llm.chat(
            "Extract entities from the text. Return STRICT JSON: {\"entities\": [...]}.",
            (answer or question or "")[:500],
        )
        for e in (_safe_json(ent_resp.text, {"entities": []}).get("entities") or []):
            if isinstance(e, str) and e.strip():
                # Filter obvious noise: single English question/function words
                # (esp. helpful when the offline stub echoes prompt fragments).
                low = e.strip().lower()
                if low in {"return", "json", "question", "answer", "where", "what",
                           "who", "when", "why", "how", "the", "a", "an"}:
                    continue
                if low.startswith("return json") or low.startswith("question"):
                    continue
                all_ents.append(e.strip())
        # Deduplicate while preserving order
        seen = set(); ordered = []
        for e in all_ents:
            n = normalize_entity(e)
            if n and n not in seen:
                seen.add(n); ordered.append(e)
        if not ordered:
            return []
        ent_emb = self.embedder.encode(ordered)
        new_keys = []
        for nm, vec in zip(ordered, ent_emb):
            ek = small.upsert_node("entity", nm, embedding=vec)
            small.upsert_edge(q_key, ek, "asked_about")
            if claim_key:
                small.upsert_edge(claim_key, ek, "confirmed_by")
            new_keys.append(ek)
        # Pairwise co_occurred_with (cap to avoid quadratic blow-up)
        for i in range(len(new_keys)):
            for j in range(i + 1, min(i + 5, len(new_keys))):
                small.upsert_edge(new_keys[i], new_keys[j], "co_occurred_with")
        return new_keys

    def turn(self, small: SmallGraph, question: str) -> TurnResult:
        if self.main is None:
            raise RuntimeError("Index first.")
        cfg = self.cfg

        # 1) Query NER → query entity seeds
        query_entities = extract_query_entities(self.llm, question)
        seeds = self._query_seed_weights(query_entities)

        # 2) (Re-)run linker on small graph entities → updates small.link_to_main
        if cfg.use_small_graph and small.num_nodes() > 0:
            self.linker.link_all(small, self.main)

        # 3) Joint PPR with cross-graph injection
        ppr = joint_personalized_pagerank(
            self.main,
            query_seed_weights=seeds,
            small=small if cfg.use_small_graph else None,
            cross_alpha=cfg.cross_graph_alpha if cfg.use_small_graph else 0.0,
            damping=cfg.ppr_damping,
            smallgraph_degree_exponent=cfg.smallgraph_degree_exponent,
        )
        ranked_chunks = self.main.chunks_from_ppr(ppr, top_k=cfg.ppr_top_k_chunks)

        # 4) Build prompt and answer
        evidence = "\n\n".join(
            f"[chunk_id={cid}] {self.main.chunk_text.get(cid,'')}"
            for cid, _s in ranked_chunks
        ) or "(no evidence)"
        ucb = _format_user_context(small) if cfg.use_small_graph else ""
        usr = ANSWER_USR.format(evidence_block=evidence,
                                user_context_block=ucb,
                                question=question)
        resp = self.llm.chat(ANSWER_SYS, usr)
        obj = _safe_json(resp.text, {"answer": "", "confidence": 0.0, "cited_chunks": []})
        ans = (obj.get("answer") or "").strip()
        conf = float(obj.get("confidence", 0.0) or 0.0)
        cites = list(obj.get("cited_chunks") or [])
        if not ans and ranked_chunks:
            # offline fallback — surface top chunk
            cid0 = ranked_chunks[0][0]
            ans = (self.main.chunk_text.get(cid0, "") or "").split(".")[0][:200]

        # 5) Update small graph
        new_keys = self._ingest_turn_into_small_graph(
            small, question, ans, query_entities, ranked_chunks,
        )
        new_links = []
        if cfg.use_small_graph and new_keys:
            new_links = self.linker.link_all(small, self.main)
        if cfg.use_small_graph:
            os.makedirs(small.save_dir or "", exist_ok=True) if small.save_dir else None
            small.save()

        retrieved_doc_ids = []
        for cid, _s in ranked_chunks:
            d = self.main.chunk_doc.get(cid, "")
            if d and d not in retrieved_doc_ids:
                retrieved_doc_ids.append(d)

        return TurnResult(
            question=question, answer=ans, confidence=conf, cited_chunks=cites,
            retrieved_chunks=ranked_chunks, retrieved_doc_ids=retrieved_doc_ids,
            query_entities=query_entities,
            cross_graph_seed_count=len(small.link_to_main) if cfg.use_small_graph else 0,
            cross_graph_alpha_used=cfg.cross_graph_alpha if cfg.use_small_graph else 0.0,
            new_links=new_links,
        )
