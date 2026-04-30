"""DuetPPR configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DuetPPRConfig:
    # ---- Models ----
    llm_model: str = "gpt-4o-mini"
    llm_base_url: Optional[str] = None
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32

    # ---- Indexing ----
    chunk_size_tokens: int = 256
    chunk_overlap_tokens: int = 32

    # ---- Main-graph PPR ----
    ppr_top_k_chunks: int = 5
    ppr_damping: float = 0.5
    # Top-K query entities to seed PPR with (from current question).
    query_top_k_entities: int = 8
    # Synonymy edge threshold inside the main graph (entity -> entity).
    main_synonymy_threshold: float = 0.83

    # ---- Cross-graph linking (THE core innovation) ----
    # Cosine similarity threshold for `links_to_main` edges.
    link_cosine_threshold: float = 0.78
    # Fuzzy-match (string) threshold (Levenshtein ratio).
    link_fuzzy_threshold: float = 0.85
    # Allow acronym match (small-graph "MIT" ↔ main-graph "Massachusetts Institute of Technology").
    link_use_acronym: bool = True
    # K candidates per small entity to consider during linking.
    link_top_k_candidates: int = 5

    # ---- Joint PPR (THE core formula) ----
    # alpha controls how much extra seed mass the small-graph injects.
    # final_seed[e] = (1-alpha) * query_seed[e] + alpha * smallgraph_lift[e]
    cross_graph_alpha: float = 0.30
    # Decay applied to small-graph entity weights based on degree (popular = trustworthy).
    smallgraph_degree_exponent: float = 0.5

    # ---- Session ----
    session_storage_dir: str = "outputs/duetppr/sessions"
    main_storage_dir: str = "outputs/duetppr/main"
    use_small_graph: bool = True

    # ---- Misc ----
    seed: int = 42
    verbose: bool = True
    extra: dict = field(default_factory=dict)
