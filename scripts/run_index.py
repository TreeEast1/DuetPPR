"""Build the main graph from a JSON corpus."""
from __future__ import annotations

import argparse, json, logging, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from duetppr import DuetPPR, DuetPPRConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--main_storage_dir", default="outputs/duetppr/main")
    p.add_argument("--llm_model", default="gpt-4o-mini")
    p.add_argument("--llm_base_url", default=None)
    p.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--main_synonymy_threshold", type=float, default=0.83)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s | %(message)s")
    cfg = DuetPPRConfig(
        llm_model=args.llm_model, llm_base_url=args.llm_base_url,
        embedding_model=args.embedding_model,
        main_storage_dir=args.main_storage_dir,
        main_synonymy_threshold=args.main_synonymy_threshold,
    )
    rag = DuetPPR(cfg)
    with open(args.corpus) as f: docs = json.load(f)
    stats = rag.index(docs)
    print("\n[INDEX DONE] main graph stats:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("Saved to", args.main_storage_dir)


if __name__ == "__main__":
    main()
