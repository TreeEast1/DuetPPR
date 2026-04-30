"""
joint_personalized_pagerank — convenience wrapper around MainGraph.personalized_pagerank
with the small graph already linked.

The math is intentionally trivial; the ENGINEERING is the part that matters
(seed assembly + linker integration). Keeping it as a standalone function makes
ablation scripts cleaner.
"""
from __future__ import annotations

from typing import Dict, Optional

from .linker import EntityLinker, derive_cross_graph_seeds
from .main_graph import MainGraph
from .small_graph import SmallGraph


def joint_personalized_pagerank(
    main: MainGraph,
    query_seed_weights: Dict[str, float],
    small: Optional[SmallGraph] = None,
    cross_alpha: float = 0.0,
    damping: float = 0.5,
    smallgraph_degree_exponent: float = 0.5,
) -> Dict[str, float]:
    """Convenience: assemble cross-graph seeds + run main-graph PPR.

    `cross_alpha == 0` ⇒ this is identical to vanilla single-graph PPR
                         (no influence from the small graph at all).
    `cross_alpha  > 0` ⇒ small-graph entities (linked via EntityLinker) are
                         injected into the seed vector with the configured share.
    """
    extra = {}
    if small is not None and cross_alpha > 0 and small.link_to_main:
        extra = derive_cross_graph_seeds(
            small, smallgraph_degree_exponent=smallgraph_degree_exponent,
        )
    return main.personalized_pagerank(
        seed_weights=query_seed_weights,
        damping=damping,
        extra_seed_weights=extra,
        cross_alpha=cross_alpha,
    )
