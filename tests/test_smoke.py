"""Offline pytest — no API key, no network, no GPU."""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from duetppr import DuetPPR, DuetPPRConfig
from duetppr.linker import EntityLinker, derive_cross_graph_seeds, _str_ratio, _acronym_match
from duetppr.small_graph import SmallGraph
from duetppr.main_graph import build_main_graph
from duetppr.embeddings import Embedder
from duetppr.llm import LLMClient


def test_acronym_and_str_helpers():
    assert _acronym_match("MIT", "Massachusetts Institute of Technology") == 1.0
    assert _acronym_match("ABC", "Massachusetts Institute of Technology") == 0.0
    assert _str_ratio("Einstein", "Einsten") > 0.9
    assert _str_ratio("Einstein", "Curie") < 0.5


def test_main_graph_index_offline():
    docs = [
        {"doc_id": "d1", "text": "Einstein worked at the IAS in Princeton. Princeton is in New Jersey."},
        {"doc_id": "d2", "text": "Marie Curie discovered Polonium and Radium."},
    ]
    embed = Embedder()
    llm = LLMClient()
    g = build_main_graph(docs, llm, embed,
                         chunk_size_tokens=80, chunk_overlap_tokens=8,
                         main_synonymy_threshold=0.95)
    s = g.stats()
    assert s["n_chunks"] >= 2
    assert s["n_entities"] >= 2


def test_linker_runs_and_links():
    embed = Embedder()
    docs = [
        {"doc_id": "d1", "text": "Einstein worked at the IAS in Princeton. He was a physicist."},
        {"doc_id": "d2", "text": "Marie Curie was a chemist. She discovered Radium."},
    ]
    llm = LLMClient()
    main = build_main_graph(docs, llm, embed, chunk_size_tokens=80, main_synonymy_threshold=0.99)
    small = SmallGraph("s_test")
    # Insert a small-graph entity that should link to a main-graph one
    if main.num_entities() > 0:
        nm = main.entity_names[0]
        v = embed.encode([nm])[0]
        small.upsert_node("entity", nm, embedding=v)
    linker = EntityLinker(link_cosine_threshold=0.5, link_fuzzy_threshold=0.5)
    rs = linker.link_all(small, main)
    assert all(isinstance(r.fused_score, float) for r in rs)
    if rs:
        assert any(r.accepted for r in rs)
    seeds = derive_cross_graph_seeds(small)
    assert isinstance(seeds, dict)


def test_full_session_loop_offline():
    cfg = DuetPPRConfig(
        chunk_size_tokens=80,
        ppr_top_k_chunks=2,
        cross_graph_alpha=0.3,
        link_cosine_threshold=0.5,
        main_storage_dir="outputs/test_duetppr/main",
        session_storage_dir="outputs/test_duetppr/sessions",
    )
    docs = [
        {"doc_id": "d1", "text": "Einstein worked at the IAS in Princeton. He was a physicist."},
        {"doc_id": "d2", "text": "Marie Curie discovered Radium and Polonium."},
    ]
    rag = DuetPPR(cfg); rag.index(docs)
    sg = rag.open_session("s_test")
    res1 = rag.turn(sg, "Where did Einstein work?")
    res2 = rag.turn(sg, "What was the field of that institute?")
    assert res1.retrieved_doc_ids
    assert res2.retrieved_doc_ids
