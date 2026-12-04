"""
train.py: contrastive fine-tuning of the embedding model with PyTorch.

What it does:
    Loads (title, abstract) pairs from the Parquet corpus, strictly excluding
    the held-out 5% test split (dataset.is_test) to prevent data leakage.
    Fine-tunes BAAI/bge-small-en-v1.5 using symmetric InfoNCE contrastive loss
    with in-batch negatives and saves the best checkpoint in SentenceTransformer
    format so embed.py / index.py / evaluate.py can load it directly.

Usage:
    python src/train.py --scope cs --num-pairs 50000
    python src/train.py --scope cs --num-pairs 2000 --epochs 1   # quick test

Input : data/processed/arxiv_<scope>/year=<YYYY>/*.parquet
Output: models/bge-small-arxiv-<scope>/
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import duckdb
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, Dataset

from dataset import (
    BGE_QUERY_PREFIX,
    DEFAULT_MODEL,
    PROCESSED_ROOT,
    is_test,
    is_val,
    pick_device,
)

MODEL_OUT_ROOT = Path("models")
MAX_QUERY_LEN = 96
MAX_PASSAGE_LEN = 256


class PairDataset(Dataset):
    """Dataset of (query, passage) text pairs for contrastive training."""

    def __init__(self, pairs: list[tuple[str, str]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.pairs[idx]


def load_splits(
    scope: str,
    num_pairs: int | None,
    val_size: int,
    seed: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Load train and validation (query, passage) pairs with zero test leakage."""
    parquet_dir = PROCESSED_ROOT / f"arxiv_{scope}"
    if not parquet_dir.exists():
        raise FileNotFoundError(f"{parquet_dir} not found. Run ingest.py first.")

    rows = duckdb.sql(
        f"SELECT id, title, abstract FROM read_parquet('{parquet_dir}/**/*.parquet')"
    ).fetchall()

    train_pairs: list[tuple[str, str]] = []
    val_pairs: list[tuple[str, str]] = []

    for doc_id, title, abstract in rows:
        if is_test(doc_id):
            continue  # Never train or validate on held-out test articles
        # Match the asymmetric prefix used at search time in index.py
        pair = (BGE_QUERY_PREFIX + title, abstract)
        if is_val(doc_id):
            val_pairs.append(pair)
        else:
            train_pairs.append(pair)

    rng = random.Random(seed)
    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    if num_pairs is not None:
        train_pairs = train_pairs[:num_pairs]
    val_pairs = val_pairs[:val_size]
    return train_pairs, val_pairs


def make_collate_fn(tokenizer):
    """Tokenize queries and passages separately to avoid padding titles to 256."""

    def collate(batch: list[tuple[str, str]]):
        queries, passages = zip(*batch)
        q_tok = tokenizer(
            list(queries),
            padding=True,
            truncation=True,
            max_length=MAX_QUERY_LEN,
            return_tensors="pt",
        )
        p_tok = tokenizer(
            list(passages),
            padding=True,
            truncation=True,
            max_length=MAX_PASSAGE_LEN,
            return_tensors="pt",
        )
        return dict(q_tok), dict(p_tok)

    return collate


def encode_batch(model: SentenceTransformer, features: dict, device: str) -> torch.Tensor:
    """Move tokenized batch to device and return L2-normalized embeddings."""
    moved = {k: v.to(device) for k, v in features.items()}
    return model(moved)["sentence_embedding"]


def contrastive_loss(
    q_emb: torch.Tensor, p_emb: torch.Tensor, temperature: float
) -> tuple[torch.Tensor, float]:
    """Symmetric InfoNCE loss over in-batch cosine similarities."""
    logits = (q_emb @ p_emb.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss = 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )
    acc = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluate_val(
    model: SentenceTransformer,
    val_loader: DataLoader,
    device: str,
    temperature: float,
) -> tuple[float, float]:
    """Compute mean validation contrastive loss and in-batch top-1 accuracy."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    steps = 0
    for q_feat, p_feat in val_loader:
        q_emb = encode_batch(model, q_feat, device)
        p_emb = encode_batch(model, p_feat, device)
        loss, acc = contrastive_loss(q_emb, p_emb, temperature)
        total_loss += loss.item()
        total_acc += acc
        steps += 1
        del q_emb, p_emb, loss

    if device == "mps":
        torch.mps.empty_cache()
        
    model.train()
    return total_loss / max(steps, 1), total_acc / max(steps, 1)


def cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.1
):
    """Linear warmup followed by cosine decay down to 0."""
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune embedding model on arXiv")
    parser.add_argument("--scope", choices=["cs", "all"], default="cs")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-pairs", type=int, default=100_000,
                        help="max training pairs (default: 100000; 0 = all train docs)")
    parser.add_argument("--val-size", type=int, default=1_024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    out_dir = args.out_dir or (MODEL_OUT_ROOT / f"bge-small-arxiv-{args.scope}")
    out_dir.mkdir(parents=True, exist_ok=True)

    num_pairs = None if args.num_pairs == 0 else args.num_pairs
    t0 = time.time()
    train_pairs, val_pairs = load_splits(args.scope, num_pairs, args.val_size, args.seed)
    print(
        f"Device: {device} | train: {len(train_pairs):,} pairs | "
        f"val: {len(val_pairs):,} pairs (loaded in {time.time() - t0:.1f} s)"
    )

    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = MAX_PASSAGE_LEN
    collate = make_collate_fn(model.tokenizer)

    # drop_last=True keeps batch sizes uniform so in-batch negative count stays constant
    train_loader = DataLoader(
        PairDataset(train_pairs),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_pairs) >= args.batch_size,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        PairDataset(val_pairs),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate,
    )

    total_steps = max(1, len(train_loader) * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = cosine_warmup_scheduler(optimizer, total_steps)

    # Measure validation baseline before any weight update
    best_val_loss, val_acc = evaluate_val(model, val_loader, device, args.temperature)
    print(f"Step 0 (base) | val_loss={best_val_loss:.4f} | val_acc={val_acc:.3f}")
    model.save(str(out_dir))

    history = [{"step": 0, "val_loss": best_val_loss, "val_acc": val_acc}]
    global_step = 0
    running_loss = 0.0
    t_start = time.time()

    model.train()
    for epoch in range(1, args.epochs + 1):
        for q_feat, p_feat in train_loader:
            optimizer.zero_grad(set_to_none=True)
            q_emb = encode_batch(model, q_feat, device)
            p_emb = encode_batch(model, p_feat, device)
            loss, _ = contrastive_loss(q_emb, p_emb, args.temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            running_loss += loss.detach().item()
            del q_emb, p_emb, loss

            if device == "mps" and global_step % 50 == 0:
                torch.mps.empty_cache()

            if global_step % args.eval_every == 0 or global_step == total_steps:
                train_loss = running_loss / (
                    args.eval_every if global_step % args.eval_every == 0
                    else (global_step % args.eval_every)
                )
                running_loss = 0.0
                val_loss, val_acc = evaluate_val(
                    model, val_loader, device, args.temperature
                )
                elapsed = time.time() - t_start
                pairs_s = (global_step * args.batch_size) / max(elapsed, 1e-6)
                marker = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    model.save(str(out_dir))
                    marker = " [saved best]"
                print(
                    f"Epoch {epoch}/{args.epochs} | step {global_step}/{total_steps} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"val_acc={val_acc:.3f} | {pairs_s:.0f} pairs/s{marker}"
                )
                history.append({
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": round(train_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "val_acc": round(val_acc, 4),
                })

    log_path = out_dir / "train_log.json"
    with log_path.open("w") as f:
        json.dump(
            {
                "scope": args.scope,
                "base_model": args.model,
                "train_pairs": len(train_pairs),
                "val_pairs": len(val_pairs),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "temperature": args.temperature,
                "best_val_loss": best_val_loss,
                "elapsed_s": round(time.time() - t_start, 1),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"Training finished in {time.time() - t_start:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()
