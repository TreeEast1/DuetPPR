"""End-to-end smoke demo (offline-safe). Walks one 3-turn session and prints
the cross-graph linker's decisions plus the joint-PPR retrieval at α=0.3."""
from __future__ import annotations

import json, logging, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from duetppr import DuetPPR, DuetPPRConfig  # noqa: E402


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "..", "data", "sample", "corpus.json")) as f: docs = json.load(f)
    with open(os.path.join(here, "..", "data", "sample", "sessions.json")) as f: sessions = json.load(f)

    cfg = DuetPPRConfig(
        main_storage_dir="outputs/duetppr_demo/main",
        session_storage_dir="outputs/duetppr_demo/sessions",
        chunk_size_tokens=120,
        ppr_top_k_chunks=3,
        cross_graph_alpha=0.3,
        link_cosine_threshold=0.75,
    )
    rag = DuetPPR(cfg)
    print("Indexing corpus ...")
    print(json.dumps(rag.index(docs), indent=2, ensure_ascii=False))

    sess = sessions[0]
    sg = rag.open_session(sess["session_id"])
    print(f"\n--- Session {sess['session_id']}: {len(sess['turns'])} turns ---")
    for i, t in enumerate(sess["turns"]):
        print(f"\n[Turn {i+1}] Q: {t['q']}")
        res = rag.turn(sg, t["q"])
        print(f"  pred:    {res.answer}")
        print(f"  gold:    {t['answers']}")
        print(f"  retrieved: {res.retrieved_doc_ids}")
        print(f"  small-graph entities now: {sg.num_nodes()}  links_to_main: {len(sg.link_to_main)}")
        if res.new_links:
            print("  cross-graph links (top 5):")
            for L in res.new_links[:5]:
                tag = "✓" if L.accepted else "·"
                print(f"    {tag} {L.sg_name!r:30} ⇒ {L.mg_name!r:30} fused={L.fused_score:.2f} {L.components}")


if __name__ == "__main__":
    main()
