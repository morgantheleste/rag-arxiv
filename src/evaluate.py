"""
evaluate.py: measure retrieval quality (BM25 vs dense vs hybrid).

Protocol:
    - Queries come from held-out articles only (see dataset.is_test), so a
      model fine-tuned later on the other 95% never saw them.
    - Each query has exactly one relevant document: the article it was
      generated from. All metrics below are computed from the rank of that
      document in the top-10 results.
    - The whole corpus stays in the index (the search is not restricted to
      test articles), which makes the task realistic.

Metrics:
    Recall@k : share of queries whose relevant document is in the top k
    MRR@10   : mean of 1 / rank (0 if the document is not in the top 10)
    nDCG@10  : 1 / log2(rank + 1) averaged over queries (single relevant doc)
    Latency  : milliseconds per query, including query encoding

Usage:
    python src/evaluate.py --scope cs                       # generated questions
    python src/evaluate.py --scope cs --titles              # quick sanity check
    python src/evaluate.py --scope cs --modes dense hybrid
    # fine-tuned model (embeddings and indexes built with --tag ft):
    python src/evaluate.py --scope cs --tag ft --model models/bge-small-arxiv-cs

Note: with --titles the query is the article title, which is also part of the
indexed text. Results are then over-optimistic; use them only as a sanity check.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from dataset import fetch_documents, is_test, sample_test_ids

EVAL_ROOT = Path("data/eval")
KS = (1, 5, 10)
TOP_K = max(KS)


def compute_metrics(ranks: list[int | None]) -> dict[str, float]:
    """Compute Recall@k, MRR@10 and nDCG@10 from the rank of the relevant doc.

    Args:
        ranks: for each query, the 1-based rank of the relevant document in
            the results, or None if it was not retrieved.
    """
    n = len(ranks)
    metrics = {}
    for k in KS:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        metrics[f"recall@{k}"] = hits / n
    metrics["mrr@10"] = sum(1.0 / r for r in ranks if r is not None and r <= 10) / n
    # With a single relevant document the ideal DCG is 1, so nDCG = DCG
    metrics["ndcg@10"] = sum(
        1.0 / math.log2(r + 1) for r in ranks if r is not None and r <= 10
    ) / n
    return metrics


def load_queries(args, index_ids: list[str]) -> list[tuple[str, str]]:
    """Return [(relevant_arxiv_id, query_text)] for the evaluation."""
    if args.titles:
        ids = sample_test_ids(index_ids, args.num_queries, args.seed)
        docs = fetch_documents(args.scope, ids)
        return [(i, docs[i][0]) for i in ids if i in docs]

    suffix = f"_limit{args.limit}" if args.limit else ""
    path = Path(args.queries) if args.queries else \
        EVAL_ROOT / f"queries_{args.scope}{suffix}.jsonl"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Generate questions first with "
            f"`python src/make_queries.py --scope {args.scope}` "
            "or use --titles for a quick sanity check."
        )

    in_index = set(index_ids)
    pairs = []
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            # Only held-out articles that are present in the index
            if rec["id"] in in_index and is_test(rec["id"]):
                pairs.append((rec["id"], rec["query"]))
    return pairs[: args.num_queries]


def evaluate_mode(searcher, queries: list[tuple[str, str]], mode: str) -> dict:
    """Run all queries in one retrieval mode and return metrics + latency."""
    ranks, latencies = [], []
    for doc_id, query in queries:
        t0 = time.perf_counter()
        hits = searcher.search_ids(query, top_k=TOP_K, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved = [h[0] for h in hits]
        ranks.append(retrieved.index(doc_id) + 1 if doc_id in retrieved else None)

    metrics = compute_metrics(ranks)
    metrics["latency_ms_mean"] = float(np.mean(latencies))
    metrics["latency_ms_p95"] = float(np.percentile(latencies, 95))
    return metrics


def print_table(results: dict[str, dict]) -> None:
    """Pretty-print one row per retrieval mode."""
    cols = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10",
            "latency_ms_mean", "latency_ms_p95"]
    header = f"{'mode':<10}" + "".join(f"{c:>17}" for c in cols)
    print("\n" + header)
    print("-" * len(header))
    for mode, m in results.items():
        print(f"{mode:<10}" + "".join(f"{m[c]:>17.3f}" for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--scope", choices=["cs", "all"], default="cs")
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate the index built with --limit N")
    parser.add_argument("--queries", type=str, default=None,
                        help="JSONL file of {id, query} (default: data/eval/...)")
    parser.add_argument("--titles", action="store_true",
                        help="use article titles as queries (optimistic)")
    parser.add_argument("--num-queries", type=int, default=500)
    parser.add_argument("--modes", nargs="+", default=["lexical", "dense", "hybrid"],
                        choices=["lexical", "dense", "hybrid"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default=None,
                        help="variant of the embeddings/indexes, e.g. 'ft'")
    parser.add_argument("--model", type=str, default=None,
                        help="model used to encode queries (default: the base BGE model)")
    args = parser.parse_args()

    # Imported here so that `--help` and unit tests do not load FAISS/torch
    from index import MODEL_NAME, HybridSearcher

    model_name = args.model or MODEL_NAME
    searcher = HybridSearcher(args.scope, args.limit, model_name, args.tag)
    queries = load_queries(args, searcher.ids.tolist())
    if not queries:
        raise SystemExit("No usable query: check the queries file and the index.")
    print(f"{len(queries)} queries | modes: {', '.join(args.modes)} | model: {model_name}")

    # Warm-up so that model loading does not distort the first latencies
    for _, q in queries[:3]:
        searcher.search_ids(q, top_k=TOP_K, mode="hybrid")

    results = {mode: evaluate_mode(searcher, queries, mode) for mode in args.modes}
    print_table(results)

    # Save the results for the README and for later comparisons
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    tag = ("titles" if args.titles else "questions") + \
        (f"_limit{args.limit}" if args.limit else "") + (f"_{args.tag}" if args.tag else "")
    out_path = EVAL_ROOT / f"results_{args.scope}_{tag}.json"
    with out_path.open("w") as f:
        json.dump({"scope": args.scope, "queries": len(queries),
                   "query_source": "titles" if args.titles else "generated questions",
                   "model": model_name,
                   "results": results}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()