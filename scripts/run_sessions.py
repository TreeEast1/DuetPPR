"""
Multi-session evaluation with cross_alpha sweep.

For each (session, turn), we compare:
  - alpha=0      : pure single-graph PPR (HippoRAG-style baseline)
  - alpha=A>0    : joint PPR (cross-graph injection ON)

Per-turn metrics: EM / token-F1 / Recall@K (over supporting_doc_ids).

Aggregates: mean per session AND a 'follow-up' subset metric — turns 2..N where
the cross-graph signal should help most. This is the headline number for the
paper.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from statistics import mean
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from duetppr import DuetPPR, DuetPPRConfig  # noqa: E402
from duetppr.evaluation import exact_match, recall_at_k, token_f1  # noqa: E402


def run_one_alpha(rag: DuetPPR, sessions: List[dict], alpha: float, top_k: int) -> dict:
    rag.cfg.cross_graph_alpha = alpha
    rag.cfg.use_small_graph = (alpha > 0)   # alpha=0 also disables the linker
    all_em, all_f1, all_rk = [], [], []
    fu_em, fu_f1, fu_rk = [], [], []   # follow-up subset (turn ≥ 2)
    detail = []
    for sess in sessions:
        sg = rag.open_session(sess["session_id"])
        # Reset the small graph between alpha runs by clearing its persisted
        # state — we want each alpha to evaluate ON THE SAME TURN STREAM, not
        # on graphs polluted by a previous run.
        sg.__init__(sg.session_id, sg.save_dir)
        for ti, t in enumerate(sess["turns"]):
            res = rag.turn(sg, t["q"])
            golds = t["answers"]; gold_docs = t.get("supporting_doc_ids", [])
            em = exact_match(res.answer, golds)
            f1 = token_f1(res.answer, golds)
            rk = recall_at_k(res.retrieved_doc_ids, gold_docs, top_k)
            all_em.append(em); all_f1.append(f1); all_rk.append(rk)
            if ti >= 1:
                fu_em.append(em); fu_f1.append(f1); fu_rk.append(rk)
            detail.append({
                "session": sess["session_id"], "turn": ti, "q": t["q"],
                "pred": res.answer, "gold": golds,
                "EM": em, "F1": round(f1, 3), f"R@{top_k}": round(rk, 3),
                "retrieved_docs": res.retrieved_doc_ids[:top_k],
                "n_links": res.cross_graph_seed_count,
                "alpha_used": res.cross_graph_alpha_used,
            })
    return {
        "alpha": alpha,
        "all": {
            "EM": round(mean(all_em) if all_em else 0.0, 4),
            "F1": round(mean(all_f1) if all_f1 else 0.0, 4),
            f"R@{top_k}": round(mean(all_rk) if all_rk else 0.0, 4),
            "n": len(all_em),
        },
        "followups": {
            "EM": round(mean(fu_em) if fu_em else 0.0, 4),
            "F1": round(mean(fu_f1) if fu_f1 else 0.0, 4),
            f"R@{top_k}": round(mean(fu_rk) if fu_rk else 0.0, 4),
            "n": len(fu_em),
        },
        "detail": detail,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--sessions", required=True)
    p.add_argument("--main_storage_dir", default="outputs/duetppr/main")
    p.add_argument("--session_storage_dir", default="outputs/duetppr/sessions")
    p.add_argument("--llm_model", default="gpt-4o-mini")
    p.add_argument("--llm_base_url", default=None)
    p.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--top_k_chunks", type=int, default=5)
    p.add_argument("--ppr_damping", type=float, default=0.5)
    p.add_argument("--alpha_sweep", default="0.0,0.2,0.3,0.5,0.7")
    p.add_argument("--reuse_index", action="store_true")
    p.add_argument("--results_out", default="outputs/duetppr/eval.json")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s | %(message)s")

    cfg = DuetPPRConfig(
        llm_model=args.llm_model, llm_base_url=args.llm_base_url,
        embedding_model=args.embedding_model,
        ppr_top_k_chunks=args.top_k_chunks, ppr_damping=args.ppr_damping,
        main_storage_dir=args.main_storage_dir,
        session_storage_dir=args.session_storage_dir,
    )
    rag = DuetPPR(cfg)
    with open(args.corpus) as f: docs = json.load(f)
    with open(args.sessions) as f: sessions = json.load(f)

    if args.reuse_index and rag.load():
        print("Reused main graph from", args.main_storage_dir)
    else:
        print("Indexing corpus ...")
        print(json.dumps(rag.index(docs), indent=2, ensure_ascii=False))

    sweeps = []
    for a_str in args.alpha_sweep.split(","):
        a = float(a_str.strip())
        print(f"\n=== cross_alpha = {a} ===")
        r = run_one_alpha(rag, sessions, a, args.top_k_chunks)
        sweeps.append(r)
        print(f"  ALL       EM={r['all']['EM']} F1={r['all']['F1']} R@{args.top_k_chunks}={r['all'][f'R@{args.top_k_chunks}']}")
        print(f"  FOLLOWUPS EM={r['followups']['EM']} F1={r['followups']['F1']} R@{args.top_k_chunks}={r['followups'][f'R@{args.top_k_chunks}']}")

    os.makedirs(os.path.dirname(args.results_out) or ".", exist_ok=True)
    with open(args.results_out, "w") as f:
        json.dump({"sweeps": sweeps}, f, indent=2, ensure_ascii=False)
    print(f"\nResults written to {args.results_out}")


if __name__ == "__main__":
    main()
