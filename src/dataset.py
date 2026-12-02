"""
dataset.py: shared helpers for the train/test split and document lookup.

The split is deterministic and depends only on the arXiv id, so that:
  - make_queries.py and evaluate.py always use the same held-out articles,
  - train.py can exclude exactly those articles from fine-tuning,
    which keeps the evaluation honest (no train/test leakage).
"""

import random
import zlib
from pathlib import Path

import duckdb
import numpy as np

PROCESSED_ROOT = Path("data/processed")
INDEX_ROOT = Path("data/indexes")

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TEST_PERCENT = 5  # share of articles held out for evaluation (never trained on)
VAL_BUCKET = TEST_PERCENT  # ~1% bucket used for training validation (never test)


def run_name(scope: str, limit: int | None = None, tag: str | None = None) -> str:
    """Shared directory name for embeddings, indexes and evaluation results."""
    parts = [f"arxiv_{scope}"]
    if tag:
        parts.append(tag)
    if limit:
        parts.append(f"limit{limit}")
    return "_".join(parts)


def pick_device() -> str:
    """Return the best available PyTorch device: CUDA, Apple MPS, or CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_test(doc_id: str) -> bool:
    """Return True if the article belongs to the held-out test split."""
    # crc32 is stable across runs and machines, unlike Python's built-in
    # hash() which is randomized for strings at every interpreter start.
    return zlib.crc32(doc_id.encode("utf-8")) % 100 < TEST_PERCENT


def is_val(doc_id: str) -> bool:
    """Return True if the article belongs to the training-time validation split."""
    return zlib.crc32(doc_id.encode("utf-8")) % 100 == VAL_BUCKET


def index_ids(scope: str, limit: int | None = None, tag: str | None = None) -> list[str]:
    """Return the arXiv ids covered by the index, in index order."""
    return np.load(INDEX_ROOT / run_name(scope, limit, tag) / "ids.npy").tolist()


def sample_test_ids(ids: list[str], n: int, seed: int = 42) -> list[str]:
    """Pick n test-split ids at random, reproducibly.

    Sorting first makes the result independent of the input order.
    """
    test_ids = sorted(i for i in ids if is_test(i))
    random.Random(seed).shuffle(test_ids)
    return test_ids[:n]


def fetch_documents(scope: str, ids: list[str]) -> dict[str, tuple[str, str]]:
    """Return {arxiv_id: (title, abstract)} for the given ids."""
    corpus_dir = PROCESSED_ROOT / f"arxiv_{scope}"
    rows = duckdb.execute(
        f"""
        SELECT id, title, abstract
        FROM read_parquet('{corpus_dir}/**/*.parquet')
        WHERE id IN (SELECT unnest(?))
        """,
        [list(ids)],
    ).fetchall()
    return {r[0]: (r[1], r[2]) for r in rows}
