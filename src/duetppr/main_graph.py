"""
MainGraph — frozen corpus knowledge graph.

A simplified HippoRAG-style index:
  - chunk nodes  (passage embeddings)
  - entity nodes (NER results, with embeddings)
  - mentions edges  : chunk  -> entity
  - relates_to edges: entity <-> entity     (from extracted triples)
  - synonymy edges  : entity <-> entity     (cosine ≥ threshold, KNN)

Importantly, `personalized_pagerank` accepts an OPTIONAL `extra_seed_weights`
argument. This is the single line of API surface that DuetPPR's small graph
uses to inject session memory into corpus retrieval.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import re
from dataclasses import dataclass, field
from hashlib import md5
from typing import Dict, List, Optional, Tuple

import igraph as ig
import numpy as np

from .chunker import chunk_document
from .embeddings import Embedder
from .llm import LLMClient

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #

def normalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def _node_key(node_type: str, content: str) -> str:
    h = md5(f"{node_type}::{normalize_entity(content)}".encode()).hexdigest()
    return f"mg-{node_type}-{h[:16]}"


# --------------------------------------------------------------------- #
# NER + triple extraction prompts
# --------------------------------------------------------------------- #

NER_SYS = """You are an information-extraction model. Given a passage, return \
STRICT JSON with two fields:
  "entities": a list of distinct entity names (people, places, organisations, \
events, named objects). Keep them surface-form-faithful (preserve original case).
  "triples":  a list of {"s": subject_entity, "p": predicate_phrase, "o": \
object_entity} triples. Use ONLY entities that appear in your "entities" list.
Limit to at most 12 entities and 12 triples per passage. Do not invent facts.
Return JSON only — no commentary."""

NER_USR = """Passage:
\"\"\"{passage}\"\"\"

Return JSON now."""

QUERY_NER_SYS = """Extract the named entities a search system should use as \
seeds for this question. Return STRICT JSON: {"entities": [...]}.
Keep them faithful to the question's wording (preserve case)."""

QUERY_NER_USR = "Question: {q}\n\nReturn JSON now."


# --------------------------------------------------------------------- #
# Robust JSON
# --------------------------------------------------------------------- #
_FENCE = re.compile(r"```(?:json)?\s*([\s\S]+?)```", re.IGNORECASE)
_OBJ = re.compile(r"\{[\s\S]*\}")


def _strip_json(text: str) -> str:
    if not text: return ""
    m = _FENCE.search(text)
    if m: text = m.group(1)
    m = _OBJ.search(text)
    if m: text = m.group(0)
    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)
    return text.strip()


def _safe_json(text: str, default=None):
    try:
        return json.loads(_strip_json(text))
    except Exception:
        return default if default is not None else {}


# --------------------------------------------------------------------- #
# MainGraph
# --------------------------------------------------------------------- #

@dataclass
class MainGraph:
    graph: ig.Graph
    nodes: Dict[str, dict]                  # key -> {type, content, ...}
    chunk_text: Dict[str, str]              # chunk_id -> text
    chunk_doc: Dict[str, str]               # chunk_id -> doc_id
    chunk_keys: List[str]                   # node keys for chunks (in insert order)
    chunk_emb: np.ndarray                   # (N_chunks, D) — same order as chunk_keys
    entity_keys: List[str]                  # node keys for entities (in insert order)
    entity_names: List[str]                 # canonical entity surface forms
    entity_emb: np.ndarray                  # (N_entities, D) — same order as entity_keys

    def num_chunks(self) -> int: return len(self.chunk_keys)
    def num_entities(self) -> int: return len(self.entity_keys)

    def stats(self) -> dict:
        rels = {}
        for e in self.graph.es:
            rels[e["relation"]] = rels.get(e["relation"], 0) + 1
        return {
            "n_chunks": self.num_chunks(),
            "n_entities": self.num_entities(),
            "n_edges": self.graph.ecount(),
            "edges_by_relation": rels,
        }

    # -- Lookup ------------------------------------------------------------
    def entity_key_by_name(self, name: str) -> Optional[str]:
        for k, n in self.nodes.items():
            if n["type"] == "entity" and normalize_entity(n["content"]) == normalize_entity(name):
                return k
        return None

    # ---------------------------------------------------------------- #
    # PPR (the cross-graph injection point)
    # ---------------------------------------------------------------- #

    def personalized_pagerank(
        self,
        seed_weights: Dict[str, float],
        damping: float = 0.5,
        extra_seed_weights: Optional[Dict[str, float]] = None,
        cross_alpha: float = 0.0,
    ) -> Dict[str, float]:
        """
        Run personalised PageRank with TWO seed sources:
          - `seed_weights` : current-query entities (NER-derived).
          - `extra_seed_weights` : entities lifted from the per-session small
            graph after entity linking. If `cross_alpha == 0` they are ignored,
            recovering the vanilla single-graph behaviour.

        The combined seed vector is L1-normalised before being passed to igraph.
        """
        n = self.graph.vcount()
        if n == 0: return {}
        reset = [0.0] * n

        # query-side seeds
        for k, w in (seed_weights or {}).items():
            if k in self.nodes:
                idx = self.graph.vs.find(name=k).index
                reset[idx] += float(w) * (1.0 - cross_alpha)

        # cross-graph seeds (only added if cross_alpha > 0)
        if extra_seed_weights and cross_alpha > 0:
            for k, w in extra_seed_weights.items():
                if k in self.nodes:
                    idx = self.graph.vs.find(name=k).index
                    reset[idx] += float(w) * cross_alpha

        s = sum(reset)
        if s <= 0: return {}
        reset = [r / s for r in reset]

        weights = self.graph.es["weight"] if self.graph.ecount() else None
        scores = self.graph.personalized_pagerank(
            reset=reset, damping=damping, weights=weights,
        )
        return {self.graph.vs[i]["name"]: float(scores[i]) for i in range(n)}

    def chunks_from_ppr(self, ppr_scores: Dict[str, float], top_k: int) -> List[Tuple[str, float]]:
        items = []
        for k, s in ppr_scores.items():
            n = self.nodes.get(k)
            if n and n["type"] == "chunk":
                items.append((n["content"], s))   # content == chunk_id
        items.sort(key=lambda kv: -kv[1])
        return items[:top_k]

    # ---------------------------------------------------------------- #
    # Persistence
    # ---------------------------------------------------------------- #

    def save(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "main_graph.pkl"), "wb") as f:
            pickle.dump({
                "graph": self.graph,
                "nodes": self.nodes,
                "chunk_text": self.chunk_text,
                "chunk_doc": self.chunk_doc,
                "chunk_keys": self.chunk_keys,
                "entity_keys": self.entity_keys,
                "entity_names": self.entity_names,
            }, f)
        np.savez(os.path.join(save_dir, "main_emb.npz"),
                 chunk_emb=self.chunk_emb, entity_emb=self.entity_emb)

    @classmethod
    def load(cls, save_dir: str) -> Optional["MainGraph"]:
        gp = os.path.join(save_dir, "main_graph.pkl")
        ep = os.path.join(save_dir, "main_emb.npz")
        if not (os.path.exists(gp) and os.path.exists(ep)): return None
        with open(gp, "rb") as f: payload = pickle.load(f)
        z = np.load(ep)
        return cls(
            graph=payload["graph"],
            nodes=payload["nodes"],
            chunk_text=payload["chunk_text"],
            chunk_doc=payload["chunk_doc"],
            chunk_keys=payload["chunk_keys"],
            chunk_emb=z["chunk_emb"],
            entity_keys=payload["entity_keys"],
            entity_names=payload["entity_names"],
            entity_emb=z["entity_emb"],
        )


# --------------------------------------------------------------------- #
# Build pipeline
# --------------------------------------------------------------------- #

def build_main_graph(
    documents: List[Dict[str, str]],
    llm: LLMClient,
    embedder: Embedder,
    chunk_size_tokens: int = 256,
    chunk_overlap_tokens: int = 32,
    main_synonymy_threshold: float = 0.83,
) -> MainGraph:
    g = ig.Graph(directed=False)
    nodes: Dict[str, dict] = {}

    chunk_text, chunk_doc = {}, {}
    chunk_keys, chunk_texts_for_emb = [], []
    entity_keys, entity_names = [], []
    entity_text_for_emb: List[str] = []
    seen_entities: Dict[str, str] = {}  # normalised name -> key

    triples_buffer: List[Tuple[str, str, str, str]] = []  # (chunk_key, s_key, p, o_key)

    # 1) Chunking & per-chunk NER+triples
    for doc in documents:
        doc_id = doc.get("doc_id") or doc.get("id") or f"doc{len(chunk_doc)}"
        text = doc.get("text") or doc.get("body") or ""
        for ci, ctext in chunk_document(text, chunk_size_tokens, chunk_overlap_tokens):
            cid = f"{doc_id}::c{ci}"
            ck = _node_key("chunk", cid)
            if ck not in nodes:
                g.add_vertex(name=ck, node_type="chunk", content=cid)
                nodes[ck] = {"type": "chunk", "content": cid, "doc_id": doc_id}
                chunk_text[cid] = ctext
                chunk_doc[cid] = doc_id
                chunk_keys.append(ck)
                chunk_texts_for_emb.append(ctext)

            # NER + triples for this chunk
            resp = llm.chat(NER_SYS, NER_USR.format(passage=ctext))
            obj = _safe_json(resp.text, default={"entities": [], "triples": []})
            ents = obj.get("entities") or []
            triples = obj.get("triples") or []

            chunk_ents: List[str] = []
            for e in ents:
                if not isinstance(e, str): continue
                nm = e.strip()
                if not nm: continue
                norm = normalize_entity(nm)
                ek = seen_entities.get(norm)
                if ek is None:
                    ek = _node_key("entity", nm)
                    seen_entities[norm] = ek
                    g.add_vertex(name=ek, node_type="entity", content=nm)
                    nodes[ek] = {"type": "entity", "content": nm}
                    entity_keys.append(ek)
                    entity_names.append(nm)
                    entity_text_for_emb.append(nm)
                # mentions edge
                eid = g.get_eid(ck, ek, directed=False, error=False)
                if eid == -1:
                    g.add_edge(ck, ek, relation="mentions", weight=1.0)
                else:
                    g.es[eid]["weight"] = float(g.es[eid]["weight"]) + 1.0
                chunk_ents.append(ek)

            for t in triples:
                if not isinstance(t, dict): continue
                s_name = t.get("s") or ""
                p = (t.get("p") or "related_to").strip()
                o_name = t.get("o") or ""
                s_norm = normalize_entity(s_name)
                o_norm = normalize_entity(o_name)
                sk, ok = seen_entities.get(s_norm), seen_entities.get(o_norm)
                if not (sk and ok and sk != ok): continue
                triples_buffer.append((ck, sk, p, ok))

    # Flush triples → relates_to edges between entities
    for (ck, sk, p, ok) in triples_buffer:
        eid = g.get_eid(sk, ok, directed=False, error=False)
        if eid == -1:
            g.add_edge(sk, ok, relation="relates_to", weight=1.0)
        else:
            g.es[eid]["weight"] = float(g.es[eid]["weight"]) + 1.0

    # 2) Embeddings
    chunk_emb = embedder.encode(chunk_texts_for_emb) if chunk_texts_for_emb else np.zeros((0, embedder.dim), dtype=np.float32)
    entity_emb = embedder.encode(entity_text_for_emb) if entity_text_for_emb else np.zeros((0, embedder.dim), dtype=np.float32)

    # 3) Synonymy edges (KNN over entity embeddings, cosine ≥ threshold)
    if entity_emb.shape[0] >= 2:
        sims = entity_emb @ entity_emb.T  # (E, E)
        n_e = entity_emb.shape[0]
        for i in range(n_e):
            for j in range(i + 1, n_e):
                s = float(sims[i, j])
                if s < main_synonymy_threshold:
                    continue
                ki, kj = entity_keys[i], entity_keys[j]
                eid = g.get_eid(ki, kj, directed=False, error=False)
                if eid == -1:
                    g.add_edge(ki, kj, relation="synonymy", weight=s)
                else:
                    # Pick max(weight, similarity) to avoid demoting strong ties.
                    g.es[eid]["weight"] = max(float(g.es[eid]["weight"]), s)

    return MainGraph(
        graph=g, nodes=nodes,
        chunk_text=chunk_text, chunk_doc=chunk_doc,
        chunk_keys=chunk_keys, chunk_emb=chunk_emb,
        entity_keys=entity_keys, entity_names=entity_names, entity_emb=entity_emb,
    )


# --------------------------------------------------------------------- #
# Query-side NER (used by retriever)
# --------------------------------------------------------------------- #

def extract_query_entities(llm: LLMClient, question: str) -> List[str]:
    resp = llm.chat(QUERY_NER_SYS, QUERY_NER_USR.format(q=question))
    obj = _safe_json(resp.text, default={"entities": []})
    out = []
    for e in obj.get("entities") or []:
        if isinstance(e, str) and e.strip():
            out.append(e.strip())
    return out
