"""
ingest.py: arXiv metadata ingestion.

What it does:
    Reads the arXiv metadata JSON Lines file (~4-5 GB), cleans the text
    fields, keeps only the useful columns and writes the result as Parquet
    partitioned by year.

Why DuckDB:
    DuckDB streams the JSON in parallel without loading it all into RAM,
    and can write Parquet directly from a SQL query.

Usage:
    python src/ingest.py --scope cs     # computer science only (cs.*)
    python src/ingest.py --scope all    # the whole corpus

Input : data/raw/arxiv-metadata-oai-snapshot.json
Output: data/processed/arxiv_<scope>/year=<YYYY>/*.parquet
"""

import argparse
import time
from pathlib import Path

import duckdb

# Default paths (relative to the repository root)
RAW_PATH = Path("data/raw/arxiv-metadata-oai-snapshot.json")
OUT_ROOT = Path("data/processed")

# Abstracts shorter than this (in characters) are considered unusable
# (empty or truncated) and are dropped.
MIN_ABSTRACT_LEN = 50


def build_query(raw_path: Path, out_dir: Path, scope: str) -> str:
    """Build the SQL query that performs the ingestion.

    Args:
        raw_path: source JSON Lines file.
        out_dir: output directory for the Parquet files.
        scope: "cs" (computer science only) or "all" (whole corpus).

    Returns:
        A SQL string ready to be executed by DuckDB.
    """
    # Optional filter: computer science categories start with "cs."
    # (e.g. "cs.CL", "cs.LG"). The `categories` field is a space-separated
    # list such as "cs.CL cs.LG".
    cs_filter = "AND categories LIKE 'cs.%'" if scope == "cs" else ""

    return f"""
    COPY (
        SELECT
            id,

            -- Collapse any run of whitespace/newlines into a single space,
            -- then trim both ends. ('g' = global: replace all occurrences,
            -- not just the first one.)
            trim(regexp_replace(title, '\\s+', ' ', 'g'))    AS title,
            trim(regexp_replace(abstract, '\\s+', ' ', 'g')) AS abstract,

            categories,

            -- First category in the list = main category
            split_part(categories, ' ', 1)                   AS main_category,

            -- The date arrives as text ("2007-05-23"): cast it to DATE
            CAST(update_date AS DATE)                        AS update_date,

            -- Column used to partition the Parquet output
            year(CAST(update_date AS DATE))                  AS year

        -- read_json reads the file directly, with no prior import step.
        -- Only the needed columns are declared: DuckDB skips the other
        -- fields (authors, versions...), which speeds up reading.
        FROM read_json(
            '{raw_path}',
            format = 'newline_delimited',   -- JSON Lines: one article per line
            columns = {{
                'id': 'VARCHAR',
                'title': 'VARCHAR',
                'abstract': 'VARCHAR',
                'categories': 'VARCHAR',
                'update_date': 'VARCHAR'
            }}
        )

        -- Drop articles without a usable abstract
        WHERE abstract IS NOT NULL
          AND length(abstract) > {MIN_ABSTRACT_LEN}
          {cs_filter}
    )
    -- Write Parquet: columnar, compressed and fast to read back.
    -- PARTITION_BY creates one sub-directory per year (year=2019/, ...),
    -- so later queries can read only the years they need.
    -- OVERWRITE_OR_IGNORE lets the script be re-run without errors.
    TO '{out_dir}' (FORMAT PARQUET, PARTITION_BY (year), OVERWRITE_OR_IGNORE);
    """


def count_documents(out_dir: Path) -> int:
    """Count the documents written (only Parquet metadata is read)."""
    # '**' matches every sub-directory (year=1991/, year=1992/, ...)
    sql = f"SELECT count(*) FROM read_parquet('{out_dir}/**/*.parquet')"
    # fetchall() returns a list of rows: [(count,)] -> [0][0]
    return duckdb.sql(sql).fetchall()[0][0]


def main() -> None:
    # --- Command-line arguments ---------------------------------------
    parser = argparse.ArgumentParser(description="arXiv corpus ingestion")
    parser.add_argument("--scope", choices=["cs", "all"], default="cs",
                        help="'cs' = computer science only, 'all' = everything")
    parser.add_argument("--raw", type=Path, default=RAW_PATH,
                        help="path to the source JSON file")
    args = parser.parse_args()

    # Fail early with a clear message if the input file is missing
    if not args.raw.exists():
        raise FileNotFoundError(
            f"{args.raw} not found. Download the Kaggle dataset first "
            "(see README)."
        )

    # Separate output directory per scope so both versions can coexist
    out_dir = OUT_ROOT / f"arxiv_{args.scope}"

    # DuckDB does not create missing parent directories, and data/ is not
    # versioned (.gitignore), so a fresh clone has no data/processed/ yet.
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    # --- Ingestion, timed (useful for the README benchmarks) ----------
    start = time.time()
    duckdb.sql(build_query(args.raw, out_dir, args.scope))
    elapsed = time.time() - start
    print(f"Ingestion ({args.scope}) finished in {elapsed:.1f} s -> {out_dir}")

    # --- Sanity check ---------------------------------------------------
    print(f"{count_documents(out_dir):,} documents written")


# Runs only when the file is executed directly,
# not when another script does `import ingest`.
if __name__ == "__main__":
    main()