"""
index.py: build FAISS (dense) and BM25 (lexical) indexes and run hybrid search.

Pipeline:
    embedding shards (embed.py) --> FAISS index (dense retrieval)
    Parquet corpus   (ingest.py) --> BM25 index  (lexical retrieval)
    both ranked lists --> Reciprocal Rank Fusion (RRF) --> final ranking

Usage:
    python src/index.py --scope cs --build
    python src/index.py --scope cs --limit 100000 --build   # subset test run
    python src/index.py --scope cs --query "transformer attention mechanism"
    python src/index.py --scope cs --query "graph neural networks" --mode dense
    # fine-tuned model (embeddings computed with embed.py --tag ft):
    python src/index.py --scope cs --tag ft --build
    python src/index.py --scope cs --tag ft --model models/bge-small-arxiv-cs --query "..."

Inputs : data/embeddings/arxiv_<scope>/shard_XXXXX(.npy | _ids.npy)
         data/processed/arxiv_<scope>/year=<YYYY>/*.parquet
Outputs: data/indexes/arxiv_<scope>/faiss.index, ids.npy, bm25/
"""

import argparse
import time
from pathlib import Path

import bm25s
import duckdb
import faiss
import numpy as np
import pyarrow as pa
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE models expect this prefix on the QUERY side only (not on documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

PROCESSED_ROOT = Path("data/processed")
EMB_ROOT = Path("data/embeddings")
INDEX_ROOT = Path("data/indexes")


def run_name(scope: str, limit: int | None = None, tag: str | None = None) -> str:
    """Directory name shared by embeddings and indexes (must match embed.py)."""
    return (f"arxiv_{scope}" + (f"_limit{limit}" if limit else "")
            + (f"_{tag}" if tag else ""))


def build_indexes(scope: str, limit: int | None = None, tag: str | None = None) -> None:
    """Build and save the FAISS and BM25 indexes.

    Both indexes use the same document order, so position i in FAISS and
    position i in BM25 refer to the same article (ids.npy[i]).
    """
    name = run_name(scope, limit, tag)
    emb_dir = EMB_ROOT / name
    parquet_dir = PROCESSED_ROOT / f"arxiv_{scope}"
    index_dir = INDEX_ROOT / name
    index_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Dense index (FAISS) -----------------------------------------
    t0 = time.time()
    # "shard_?????.npy" matches vector shards only (not "*_ids.npy" files)
    vec_files = sorted(emb_dir.glob("shard_?????.npy"))
    if not vec_files:
        raise FileNotFoundError(f"No embedding shard found in {emb_dir}")

    faiss_index = None
    all_ids = []
    for vec_file in vec_files:
        ids_file = vec_file.with_name(vec_file.stem + "_ids.npy")
        # An interrupted embedding run can leave a vector shard without its
        # ids file: without ids we cannot know which articles it contains.
        if not ids_file.exists():
            print(f"WARNING: {vec_file.name} has no ids file, skipping it")
            continue

        # Shards are stored as float16 on disk; FAISS needs float32
        vecs = np.load(vec_file).astype(np.float32)
        if faiss_index is None:
            # Exact inner-product index. Vectors are L2-normalized, so the
            # inner product equals cosine similarity.
            faiss_index = faiss.IndexFlatIP(vecs.shape[1])
        faiss_index.add(vecs)  # shard by shard: no giant intermediate matrix
        all_ids.append(np.load(ids_file))

    if faiss_index is None:
        raise FileNotFoundError(f"No complete shard (vectors + ids) in {emb_dir}")

    ids_array = np.concatenate(all_ids)
    # Each article must appear once, otherwise results would contain duplicates
    assert len(set(ids_array.tolist())) == len(ids_array), \
        "duplicate ids across shards"

    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))
    np.save(index_dir / "ids.npy", ids_array)
    print(f"FAISS index built ({faiss_index.ntotal:,} vectors) "
          f"in {time.time() - t0:.1f} s")

    # --- 2. Lexical index (BM25) ----------------------------------------
    t1 = time.time()
    con = duckdb.connect()
    # Register the ids in FAISS order, then let DuckDB join them with the
    # Parquet corpus. ORDER BY pos guarantees corpus[i] <-> FAISS vector i,
    # and only the indexed documents are loaded (important with --limit).
    ids_table = pa.table({"pos": np.arange(len(ids_array)),
                          "id": ids_array.tolist()})
    con.register("ids_table", ids_table)
    rows = con.execute(
        f"""
        SELECT p.title || '. ' || p.abstract
        FROM ids_table t
        JOIN read_parquet('{parquet_dir}/**/*.parquet') p ON p.id = t.id
        ORDER BY t.pos
        """
    ).fetchall()
    corpus = [r[0] for r in rows]
    # Safety check: every indexed id must exist exactly once in the corpus
    assert len(corpus) == len(ids_array), "corpus / ids length mismatch"

    corpus_tokens = bm25s.tokenize(corpus, stopwords="en")
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    retriever.save(str(index_dir / "bm25"))
    print(f"BM25 index built in {time.time() - t1:.1f} s")


def rrf(rankings: list[list[int]], rrf_k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion of several ranked lists of document positions.

    Each document gets the sum of 1 / (rrf_k + rank) over the lists in which
    it appears. This needs no score normalization between FAISS and BM25.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridSearcher:
    """Loads the indexes once and answers many queries.

    Loading the model and the indexes is expensive, so this object is meant
    to be created once and reused (FastAPI app, evaluation loop).
    """

    def __init__(self, scope: str, limit: int | None = None,
                 model_name: str = MODEL_NAME, tag: str | None = None):
        index_dir = INDEX_ROOT / run_name(scope, limit, tag)
        corpus_dir = PROCESSED_ROOT / f"arxiv_{scope}"
        self.parquet_glob = f"{corpus_dir}/**/*.parquet"

        self.ids = np.load(index_dir / "ids.npy")
        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        self.bm25 = bm25s.BM25.load(str(index_dir / "bm25"), load_corpus=False)
        self.model = SentenceTransformer(model_name)
        self.con = duckdb.connect()

    def dense(self, query: str, k: int) -> list[int]:
        """Top-k document positions according to the FAISS index."""
        q_vec = self.model.encode(
            [BGE_QUERY_PREFIX + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        _, idx = self.faiss_index.search(q_vec, k)
        return [int(i) for i in idx[0] if i >= 0]  # -1 = no result

    def lexical(self, query: str, k: int) -> list[int]:
        """Top-k document positions according to BM25."""
        q_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        idx, _ = self.bm25.retrieve(q_tokens, k=k, show_progress=False)
        return [int(i) for i in idx[0]]

    def search_ids(self, query: str, top_k: int = 10, mode: str = "hybrid",
                   pool: int = 50) -> list[tuple[str, float]]:
        """Return [(arxiv_id, score)] without fetching metadata (fast).

        Args:
            mode: "dense", "lexical" or "hybrid" (RRF of both).
            pool: number of candidates taken from each retriever before fusion.
        """
        rankings = []
        if mode in ("dense", "hybrid"):
            rankings.append(self.dense(query, pool))
        if mode in ("lexical", "hybrid"):
            rankings.append(self.lexical(query, pool))
        fused = rrf(rankings)[:top_k]
        return [(str(self.ids[idx]), score) for idx, score in fused]

    def search(self, query: str, top_k: int = 10, mode: str = "hybrid") -> list[dict]:
        """Like search_ids, but returns title, category, year and abstract."""
        hits = self.search_ids(query, top_k, mode)
        top_ids = [doc_id for doc_id, _ in hits]

        # Parameterized query: no string concatenation of ids into SQL
        rows = self.con.execute(
            f"""
            SELECT id, title, main_category, year, abstract
            FROM read_parquet('{self.parquet_glob}')
            WHERE id IN (SELECT unnest(?))
            """,
            [top_ids],
        ).fetchall()
        meta = {r[0]: r for r in rows}

        results = []
        for doc_id, score in hits:
            _, title, category, year, abstract = meta[doc_id]
            results.append({
                "id": doc_id,
                "score": round(score, 5),
                "year": year,
                "category": category,
                "title": title,
                "abstract": abstract,
            })
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build indexes / search")
    parser.add_argument("--scope", choices=["cs", "all"], default="cs")
    parser.add_argument("--limit", type=int, default=None,
                        help="use the subset embedded with embed.py --limit N")
    parser.add_argument("--tag", type=str, default=None,
                        help="variant name, e.g. 'ft' for a fine-tuned model")
    parser.add_argument("--model", type=str, default=MODEL_NAME,
                        help="model used to encode queries (must match the embeddings)")
    parser.add_argument("--build", action="store_true", help="build the indexes")
    parser.add_argument("--query", type=str, default=None, help="run a search")
    parser.add_argument("--mode", choices=["dense", "lexical", "hybrid"],
                        default="hybrid")
    args = parser.parse_args()

    if args.build:
        build_indexes(args.scope, args.limit, args.tag)
    if args.query:
        searcher = HybridSearcher(args.scope, args.limit, args.model, args.tag)
        for i, hit in enumerate(searcher.search(args.query, mode=args.mode), start=1):
            print(f"\n[{i}] ({hit['year']} | {hit['category']} | "
                  f"score={hit['score']}) {hit['title']}")
            print(f"    {hit['abstract'][:250]}...")


if __name__ == "__main__":
    main()