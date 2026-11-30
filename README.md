# arXiv Semantic Search & RAG

Semantic search and retrieval-augmented generation (RAG) over **3.2 million
arXiv abstracts**. The project combines a scalable data pipeline (DuckDB +
Parquet), a fine-tuned embedding model (PyTorch) and a hybrid retrieval stack,
served through a FastAPI backend and a Streamlit demo.

> **Status:** work in progress. See the [roadmap](#roadmap) for what is done.

## Goals

- Build an end-to-end pipeline on a corpus too large to handle naively
  (4-5 GB of raw JSON, millions of documents).
- Fine-tune a sentence-embedding model with PyTorch and measure the gain
  against the base model.
- Combine dense (FAISS) and lexical (BM25) retrieval, rerank the results,
  and generate answers with sources using a local LLM.
- Document performance honestly: retrieval metrics, latency, scalability.

## Architecture

```
arXiv metadata (JSON Lines, ~4-5 GB)
        │
        ▼
 [1] Ingestion      DuckDB  ──►  Parquet, partitioned by year
        │
        ▼
 [2] Embeddings     sentence-transformers (bge-small-en-v1.5), batched, sharded
        │
        ▼
 [3] Fine-tuning    PyTorch, contrastive learning (title → abstract pairs)
        │
        ▼
 [4] Indexing       FAISS (dense) + BM25 (lexical)  ──►  hybrid retrieval
        │
        ▼
 [5] Reranking + RAG   cross-encoder reranker, local LLM via Ollama
        │
        ▼
 [6] Serving        FastAPI + Streamlit demo
```

## Dataset

[arXiv metadata snapshot](https://www.kaggle.com/datasets/Cornell-University/arxiv)
from Kaggle (titles, abstracts, categories, dates). Full texts are not used.

Fields kept after ingestion: `id`, `title`, `abstract`, `categories`,
`main_category`, `update_date`, `year`. Abstracts shorter than 50 characters
are dropped.

## Project structure

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── ingest.py      # JSON Lines -> partitioned Parquet (DuckDB)
│   ├── embed.py       # batched, resumable embedding computation
│   ├── index.py       # FAISS / BM25 indexes (planned)
│   ├── train.py       # PyTorch fine-tuning (planned)
│   ├── evaluate.py    # retrieval metrics (planned)
│   ├── rag.py         # reranking + generation (planned)
│   └── api.py         # FastAPI backend (planned)
├── app.py             # Streamlit demo (planned)
├── notebooks/         # exploration
├── tests/
└── data/              # not versioned (raw, processed, embeddings)
```

## Getting started

### 1. Environment

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data

Configure your Kaggle credentials (see the
[Kaggle API docs](https://www.kaggle.com/docs/api)), then:

```bash
kaggle datasets download -d Cornell-University/arxiv -p data/raw --unzip
```

### 3. Ingestion

```bash
python src/ingest.py --scope cs    # computer science only
python src/ingest.py --scope all   # whole corpus
```

### 4. Embeddings

```bash
python src/embed.py --scope cs --limit 1000   # quick test
python src/embed.py --scope cs                # full run (resumable)
```

The device is selected automatically: CUDA, then Apple MPS, then CPU.

## Results

### Ingestion benchmark

Measured on a MacBook Air M5 (no dedicated GPU).

| Scope | Documents | Time |
|-------|-----------|------|
| `cs` (computer science) | 862,980 | 4.0 s |
| `all` (whole corpus)    | 3,269,138 | 12.5 s |

### Embedding throughput

_To be completed._

### Retrieval quality

_To be completed: Recall@k, MRR, nDCG for BM25, base model, fine-tuned model,
hybrid, hybrid + reranking._

### Scalability

_To be completed: indexing time and query latency on 1%, 10% and 100% of the
corpus._

## Roadmap

- [x] Data ingestion (DuckDB → Parquet)
- [ ] Embedding computation (batched, resumable)
- [ ] FAISS index and search function
- [ ] BM25 and hybrid retrieval
- [ ] Fine-tuning with PyTorch and evaluation
- [ ] Cross-encoder reranking
- [ ] RAG with a local LLM
- [ ] FastAPI backend and Streamlit demo
- [ ] Benchmarks and final report

## Tech stack

Python, DuckDB, Parquet, PyTorch, sentence-transformers, FAISS, FastAPI,
Streamlit, Ollama.

## License

MIT. The arXiv metadata is subject to the terms stated on its Kaggle page.