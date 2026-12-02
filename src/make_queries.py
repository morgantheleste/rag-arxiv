"""
make_queries.py: generate evaluation questions with a local LLM (Ollama).

Why:
    Using article titles as queries would be too easy: the title is part of
    the indexed text, so BM25 finds it almost every time. Instead, a small
    LLM reads each held-out abstract and writes the question a researcher
    could type to find that paper. The relevant document for a question is
    the article it was generated from.

Usage:
    ollama serve                      # must be running (or the Ollama app open)
    python src/make_queries.py --scope cs --num 500

Output: data/eval/queries_<scope>.jsonl, one JSON object per line:
        {"id": "<arxiv id>", "query": "<generated question>"}

The script is resumable: ids already present in the output file are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import ollama

from dataset import fetch_documents, index_ids, sample_test_ids

LLM_NAME = "qwen2.5:3b"
EVAL_ROOT = Path("data/eval")

PROMPT = """You are building a search benchmark. Read the abstract below and write \
ONE question that a researcher could type into a search engine to find this paper.

Rules:
- Maximum 20 words.
- Paraphrase the idea; do not copy long phrases from the abstract.
- Do not mention "the paper", "the authors" or "this study".
- Output only the question, nothing else.

Abstract: {abstract}
"""


def clean_question(text: str) -> str:
    """Keep the first non-empty line and strip quotes/whitespace."""
    for line in text.strip().splitlines():
        line = line.strip().strip('"').strip("'").strip()
        if line:
            return line
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation questions")
    parser.add_argument("--scope", choices=["cs", "all"], default="cs")
    parser.add_argument("--limit", type=int, default=None,
                        help="sample only among articles of the --limit index")
    parser.add_argument("--num", type=int, default=500,
                        help="number of questions to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=LLM_NAME)
    args = parser.parse_args()

    # Fail early with a clear message if the Ollama server is not reachable
    try:
        ollama.list()
    except Exception as exc:
        raise SystemExit(
            f"Cannot reach Ollama ({exc}). Start it with `ollama serve` "
            f"or open the app, then run `ollama pull {args.model}`."
        )

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    out_path = EVAL_ROOT / f"queries_{args.scope}{suffix}.jsonl"

    # Same sampling function as evaluate.py: held-out articles only
    ids = sample_test_ids(index_ids(args.scope, args.limit), args.num, args.seed)
    docs = fetch_documents(args.scope, ids)

    # Resume support: skip ids that already have a question
    done = set()
    if out_path.exists():
        with out_path.open() as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [i for i in ids if i not in done and i in docs]
    print(f"{len(done)} questions already done, {len(todo)} to generate "
          f"with {args.model} -> {out_path}")

    start = time.time()
    with out_path.open("a") as out:
        for n, doc_id in enumerate(todo, start=1):
            _, abstract = docs[doc_id]
            response = ollama.chat(
                model=args.model,
                messages=[{"role": "user",
                           "content": PROMPT.format(abstract=abstract)}],
                options={"temperature": 0.3},
            )
            question = clean_question(response["message"]["content"])
            if not question:
                continue  # skip empty generations
            out.write(json.dumps({"id": doc_id, "query": question}) + "\n")
            out.flush()  # keep progress even if the run is interrupted
            if n % 10 == 0 or n == len(todo):
                rate = n / (time.time() - start)
                print(f"{n}/{len(todo)} | {rate:.2f} questions/s | {question}")

    print(f"Done in {time.time() - start:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
