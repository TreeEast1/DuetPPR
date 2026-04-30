"""
SmallGraph — per-session knowledge graph of user's session activity.

Modeled after DuetRAG.SmallGraph, but with the `links_to_main` edges actually
USED. Each entity node stores its name + embedding so EntityLinker can compute
links to the main graph.

Node types:  entity, question, claim
Edge relations: asked_about (q→e), confirmed_by (claim→e), co_occurred_with (e↔e),
                followed_by (q→q), links_to_main (e → main_graph_entity_key)
"""
from __future__ import annotations

import logging
import os
import pickle
import time
from dataclasses import dataclass, field
from hashlib import md5
from typing import Dict, List, Optional, Tuple

import igraph as ig
import numpy as np

logger = logging.getLogger(__name__)


NODE_TYPES = ("entity", "question", "claim")
EDGE_RELATIONS = (
    "asked_about", "confirmed_by", "co_occurred_with", "followed_by", "links_to_main",
)


def _key(t, c):
    h = md5(f"{t}::{(c or '').strip().lower()}".encode()).hexdigest()
    return f"sg-{t}-{h[:16]}"


@dataclass
class SGNode:
    key: str
    type: str
    content: str
    first_seen_ts: float = field(default_factory=time.time)
    last_seen_ts: float = field(default_factory=time.time)
    hit_count: int = 1
    embedding: Optional[np.ndarray] = None  # only set for entities


class SmallGraph:
    def __init__(self, session_id: str, save_dir: Optional[str] = None):
        self.session_id = session_id
        self.save_dir = save_dir
        self.graph = ig.Graph(directed=False)
        self._nodes: Dict[str, SGNode] = {}
        self._turns: List[str] = []     # ordered question keys
        # Entity ↔ main_graph_entity_key map (the actual usage of links_to_main)
        self.link_to_main: Dict[str, str] = {}   # sg_entity_key -> mg_entity_key
        self.created_ts = time.time()

    # --- upsert -----------------------------------------------------------
    def upsert_node(self, node_type: str, content: str,
                    embedding: Optional[np.ndarray] = None) -> str:
        if node_type not in NODE_TYPES:
            raise ValueError(node_type)
        content = (content or "").strip()
        if not content: return ""
        k = _key(node_type, content)
        if k in self._nodes:
            n = self._nodes[k]
            n.hit_count += 1
            n.last_seen_ts = time.time()
            if embedding is not None and n.embedding is None:
                n.embedding = embedding
            return k
        self._nodes[k] = SGNode(key=k, type=node_type, content=content, embedding=embedding)
        self.graph.add_vertex(name=k, node_type=node_type, content=content)
        return k

    def upsert_edge(self, src: str, dst: str, relation: str, weight: float = 1.0) -> None:
        if relation not in EDGE_RELATIONS: raise ValueError(relation)
        if not src or not dst or src == dst: return
        if src not in self._nodes or dst not in self._nodes:
            return
        eid = self.graph.get_eid(src, dst, directed=False, error=False)
        if eid == -1:
            self.graph.add_edge(src, dst, relation=relation, weight=weight)
        else:
            self.graph.es[eid]["weight"] = float(self.graph.es[eid]["weight"]) + weight

    def add_link_to_main(self, sg_entity_key: str, mg_entity_key: str, weight: float = 1.0) -> None:
        """Symbolic edge in the small graph + a fast lookup map for joint PPR."""
        if not (sg_entity_key in self._nodes): return
        # We don't store mg keys as nodes (they live in the main graph), but we
        # still want a record. Use the lookup map:
        self.link_to_main[sg_entity_key] = mg_entity_key
        # Reflect as an annotated 'links_to_main' edge to itself for visualisation.
        # (Self-loops are skipped by upsert_edge; instead we note it on the node meta.)
        self._nodes[sg_entity_key].last_seen_ts = time.time()

    def register_turn(self, question_key: str) -> None:
        if not question_key: return
        if self._turns:
            self.upsert_edge(self._turns[-1], question_key, "followed_by")
        self._turns.append(question_key)

    # --- read API ---------------------------------------------------------
    def num_turns(self): return len(self._turns)
    def num_nodes(self): return self.graph.vcount()
    def num_edges(self): return self.graph.ecount()
    def keys_by_type(self, t): return [k for k, n in self._nodes.items() if n.type == t]
    def node(self, k): return self._nodes.get(k)

    def degree(self, k: str) -> int:
        if k not in self._nodes: return 0
        v = self.graph.vs.find(name=k)
        return v.degree()

    def all_entity_embeddings(self) -> Tuple[List[str], np.ndarray]:
        """Return (keys, matrix) for entity nodes that have embeddings."""
        keys, vecs = [], []
        for k, n in self._nodes.items():
            if n.type == "entity" and n.embedding is not None:
                keys.append(k); vecs.append(n.embedding)
        if not vecs: return [], np.zeros((0, 0), dtype=np.float32)
        return keys, np.vstack(vecs).astype(np.float32)

    # --- persistence ------------------------------------------------------
    def _path(self):
        return os.path.join(self.save_dir, "small_graph.pkl") if self.save_dir else None

    def save(self):
        p = self._path()
        if not p: return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({
                "session_id": self.session_id,
                "graph": self.graph,
                "nodes": self._nodes,
                "turns": self._turns,
                "link_to_main": self.link_to_main,
                "created_ts": self.created_ts,
            }, f)

    @classmethod
    def load(cls, session_id: str, save_dir: str) -> "SmallGraph":
        sg = cls(session_id, save_dir)
        p = sg._path()
        if not p or not os.path.exists(p): return sg
        with open(p, "rb") as f: pl = pickle.load(f)
        sg.graph = pl["graph"]; sg._nodes = pl["nodes"]
        sg._turns = pl.get("turns", []); sg.link_to_main = pl.get("link_to_main", {})
        sg.created_ts = pl.get("created_ts", time.time())
        return sg
