"""
embed.py: compute dense embeddings for the arXiv corpus.

What it does:
    Reads the Parquet files produced by ingest.py, encodes "title + abstract"
    with a sentence-transformers model and saves the vectors in shards
    (one .npy file per chunk of documents). Shards that already exist are
    skipped, so an interrupted run can be resumed.

Usage:
    python src/embed.py --scope cs --limit 1000   # quick test / benchmark
    python src/embed.py --scope cs                # full run

Input : data/processed/arxiv_<scope>/year=<YYYY>/*.parquet
Output: data/embeddings/arxiv_<scope>/shard_XXXXX.npy      (vectors, float16)
        data/embeddings/arxiv_<scope>/shard_XXXXX_ids.npy  (arXiv ids)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from sentence_transformers import SentenceTransformer

from dataset import DEFAULT_MODEL, pick_device, run_name

PROCESSED_ROOT = Path("data/processed")
EMB_ROOT = Path("data/embeddings")

# Longer inputs are truncated. Most abstracts fit in 256 tokens, and attention
# cost grows with length, so this keeps encoding fast.
MAX_SEQ_LENGTH = 256

# Number of documents per Parquet batch = per saved shard.
SHARD_SIZE = 50_000


def iter_batches(parquet_dir: Path):
    """Yield Arrow record batches (id, title, abstract) from the Parquet dataset.

    The scan streams the data, so memory stays bounded. File discovery order
    is deterministic, which makes shard numbers stable between runs
    (required for resuming).
    """
    # partitioning="hive" understands the year=YYYY/ sub-directories
    dataset = ds.dataset(parquet_dir, format="parquet", partitioning="hive")
    scanner = dataset.scanner(
        columns=["id", "title", "abstract"],  # read only what we need
        batch_size=SHARD_SIZE,
    )
    yield from scanner.to_batches()


def main() -> None:
    # --- Command-line arguments ---------------------------------------
    parser = argparse.ArgumentParser(description="Compute arXiv embeddings")
    parser.add_argument("--scope", choices=["cs", "all"], default="cs")
    parser.add_argument("--limit", type=int, default=None,
                        help="only embed the first N documents (test mode)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="HuggingFace id or local fine-tuned model directory")
    parser.add_argument("--tag", type=str, default=None,
                        help="optional run tag (e.g. 'ft') to avoid overwriting baseline")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="encoding batch size (default depends on device)")
    args = parser.parse_args()

    parquet_dir = PROCESSED_ROOT / f"arxiv_{args.scope}"
    if not parquet_dir.exists():
        raise FileNotFoundError(f"{parquet_dir} not found. Run ingest.py first.")

    # Test / tagged runs go to their own directory so they never mix with baseline
    out_dir = EMB_ROOT / run_name(args.scope, args.limit, args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Model ----------------------------------------------------------
    device = pick_device()
    # Smaller batches on MPS: unified memory is shared with the system
    batch_size = args.batch_size or (256 if device == "cuda" else 64)
    print(f"Device: {device} | model: {args.model} | batch size: {batch_size}")

    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH

    # --- Encoding loop --------------------------------------------------
    done = 0          # documents processed so far (including skipped shards)
    encoded = 0       # documents actually encoded in this run
    start = time.time()

    for shard_idx, batch in enumerate(iter_batches(parquet_dir)):
        if args.limit is not None and done >= args.limit:
            break
        if args.limit is not None:
            batch = batch.slice(0, args.limit - done)  # trim the last shard

        vec_path = out_dir / f"shard_{shard_idx:05d}.npy"
        ids_path = out_dir / f"shard_{shard_idx:05d}_ids.npy"
        done += batch.num_rows

        # Resume support: skip shards that were already computed
        if vec_path.exists() and ids_path.exists():
            print(f"shard {shard_idx:05d}: already done, skipping")
            continue

        ids = batch.column("id").to_pylist()
        titles = batch.column("title").to_pylist()
        abstracts = batch.column("abstract").to_pylist()

        # Document text = "title. abstract". BGE models need no prefix for
        # documents (a prefix is only added on the query side at search time).
        texts = [f"{t}. {a}" for t, a in zip(titles, abstracts)]

        # normalize_embeddings=True gives unit-length vectors, so the inner
        # product equals cosine similarity (what FAISS IndexFlatIP will use).
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        # float16 halves disk usage; convert back to float32 before FAISS.
        np.save(vec_path, embeddings.astype(np.float16))
        np.save(ids_path, np.array(ids, dtype=str))

        encoded += len(texts)
        rate = encoded / (time.time() - start)
        print(f"shard {shard_idx:05d}: {done:,} docs processed | {rate:,.0f} docs/s")

    elapsed = time.time() - start
    print(f"Done: {encoded:,} docs encoded in {elapsed:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()