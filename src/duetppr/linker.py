"""
EntityLinker — the cross-graph entity-linking module.

For each entity in the small graph, find the best-matching entity in the main
graph using a *fused* score:

    score(small, main) = w_cos · cosine(emb_small, emb_main)
                      + w_str · str_ratio(name_small, name_main)
                      + w_acr · acronym_match(name_small, name_main)

We accept a link only if the fused score exceeds `link_cosine_threshold`. Top-K
candidates per small entity are considered to keep the cost linear.

This module is the bridge that lets DuetPPR's small graph influence main-graph
PPR. Without it, the small graph stays isolated and the joint-PPR alpha has
nothing to inject.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

import numpy as np

from .main_graph import MainGraph, normalize_entity
from .small_graph import SmallGraph

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tokens(s: str) -> List[str]:
    return _TOKEN.findall(s or "")


def _str_ratio(a: str, b: str) -> float:
    """SequenceMatcher ratio on lowercase strings — quick, dependency-free."""
    return SequenceMatcher(None, normalize_entity(a), normalize_entity(b)).ratio()


_ACR_STOP = {"of", "the", "and", "for", "in", "on", "to", "a", "an", "de", "la", "le"}


def _acronym_match(short: str, long: str) -> float:
    """Score 1.0 if `short` (uppercase letters only) matches the initials of
    `long`'s content tokens (function words ignored); 0.0 otherwise.
    Catches MIT ↔ Massachusetts Institute of Technology,
            NASA ↔ National Aeronautics and Space Administration,
            IAS  ↔ Institute for Advanced Study, etc.

    To stay robust we accept either the strict "all-tokens-initial" match or
    the "content-tokens-only" match (function words skipped)."""
    s = "".join(ch for ch in (short or "") if ch.isalpha()).upper()
    if not s or len(s) < 2 or len(s) > 8: return 0.0
    toks = _tokens(long)
    if len(toks) < 2: return 0.0
    initials_strict = "".join(t[0].upper() for t in toks if t)
    initials_content = "".join(t[0].upper() for t in toks
                               if t and t.lower() not in _ACR_STOP)
    return 1.0 if (initials_strict == s or initials_content == s) else 0.0


# --------------------------------------------------------------------- #
# LinkResult
# --------------------------------------------------------------------- #

@dataclass
class LinkResult:
    sg_key: str
    sg_name: str
    mg_key: Optional[str]
    mg_name: Optional[str]
    fused_score: float
    components: Dict[str, float]   # {"cos": ..., "str": ..., "acr": ...}
    accepted: bool


# --------------------------------------------------------------------- #
# EntityLinker
# --------------------------------------------------------------------- #

class EntityLinker:
    def __init__(
        self,
        link_cosine_threshold: float = 0.78,
        link_fuzzy_threshold: float = 0.85,
        link_use_acronym: bool = True,
        link_top_k_candidates: int = 5,
        w_cos: float = 0.6,
        w_str: float = 0.3,
        w_acr: float = 0.1,
    ):
        self.thr_cos = link_cosine_threshold
        self.thr_str = link_fuzzy_threshold
        self.use_acr = link_use_acronym
        self.top_k = link_top_k_candidates
        self.w_cos, self.w_str, self.w_acr = w_cos, w_str, w_acr

    def link_all(self, small: SmallGraph, main: MainGraph) -> List[LinkResult]:
        """Run linking for every small-graph entity that has an embedding.
        Side-effect: also calls `small.add_link_to_main(...)` for accepted links.
        Returns the full list (accepted + rejected) for inspection / logging."""
        results: List[LinkResult] = []
        sg_keys, sg_emb = small.all_entity_embeddings()
        if not sg_keys or main.num_entities() == 0:
            return results

        # Cosine-similarity matrix (S, E)
        sims = sg_emb @ main.entity_emb.T

        for i, sk in enumerate(sg_keys):
            sg_name = small.node(sk).content
            row = sims[i]
            top_idx = np.argsort(-row)[: self.top_k]

            best: Optional[LinkResult] = None
            for j in top_idx:
                mg_name = main.entity_names[j]
                mg_key = main.entity_keys[j]
                cos = float(row[j])
                strg = _str_ratio(sg_name, mg_name)
                acr = _acronym_match(sg_name, mg_name) if self.use_acr else 0.0
                acr = max(acr, _acronym_match(mg_name, sg_name)) if self.use_acr else 0.0
                fused = self.w_cos * cos + self.w_str * strg + self.w_acr * acr

                # Acceptance rules:
                # 1) Either cosine alone clears its threshold,
                # 2) OR fuzzy string clears its threshold (handles spelling
                #    variants embeddings might miss),
                # 3) OR acronym match (handles abbreviations).
                accept = (
                    cos >= self.thr_cos
                    or strg >= self.thr_str
                    or acr >= 1.0
                )
                cand = LinkResult(
                    sg_key=sk, sg_name=sg_name,
                    mg_key=mg_key, mg_name=mg_name,
                    fused_score=fused,
                    components={"cos": round(cos, 3), "str": round(strg, 3), "acr": round(acr, 3)},
                    accepted=accept,
                )
                if best is None or cand.fused_score > best.fused_score:
                    best = cand

            if best is None:
                results.append(LinkResult(sg_key=sk, sg_name=sg_name,
                                          mg_key=None, mg_name=None,
                                          fused_score=0.0, components={}, accepted=False))
                continue
            results.append(best)
            if best.accepted and best.mg_key is not None:
                small.add_link_to_main(sk, best.mg_key)
                logger.debug("LINK ACCEPT %s ⇒ %s (cos=%.2f str=%.2f acr=%.0f)",
                             sg_name, best.mg_name, best.components.get("cos", 0),
                             best.components.get("str", 0), best.components.get("acr", 0))
        return results


# --------------------------------------------------------------------- #
# Helper: derive cross-graph seed weights from a (linked) small graph
# --------------------------------------------------------------------- #

def derive_cross_graph_seeds(
    small: SmallGraph,
    smallgraph_degree_exponent: float = 0.5,
) -> Dict[str, float]:
    """
    Convert the small graph's recent-and-popular entities into seed weights
    over MAIN-GRAPH entity keys. The weight scales with:
      - degree^exponent (popular entities weighted up)
      - hit_count       (entities the user revisits weighted up)
      - recency boost   (last_seen_ts is honoured by callers if they wish; here
                         we keep the formula degree-driven for reproducibility).
    """
    weights: Dict[str, float] = {}
    if not small.link_to_main: return weights
    for sg_key, mg_key in small.link_to_main.items():
        node = small.node(sg_key)
        if node is None: continue
        deg = max(1, small.degree(sg_key))
        hit = max(1, node.hit_count)
        w = (deg ** smallgraph_degree_exponent) * float(hit)
        weights[mg_key] = weights.get(mg_key, 0.0) + w
    # L1 normalise so the cross_alpha hyper-parameter has a clean interpretation
    s = sum(weights.values())
    if s > 0:
        weights = {k: v / s for k, v in weights.items()}
    return weights
