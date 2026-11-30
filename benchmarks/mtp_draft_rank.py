"""Rank a model's tokens by how often they occur in text files, for a draft-head vocabulary shortlist (FT_MTP_DRAFT_RANK).

    python benchmarks/mtp_draft_rank.py MODEL.gguf OUT.pt PATH [PATH ...] [--max-mb 40]

Special and added tokens come first (a chat model emits them, a corpus rarely holds them), then tokens by frequency in the
files, then every remaining token in id order, so any prefix of the ranking is a usable shortlist.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

SUFFIXES = {".py", ".md", ".txt", ".rst", ".c", ".h", ".cpp", ".cu", ".js", ".ts", ".json", ".toml", ".yaml", ".yml", ".sh", ".rs", ".go", ".java", ".html", ".css"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--max-mb", type=float, default=40.0)
    args = ap.parse_args()
    from freetoken.models.gguf.tokenizer import load_gguf_tokenizer

    tok = load_gguf_tokenizer(args.model)
    vocab = len(tok)
    counts = torch.zeros(vocab, dtype=torch.int64)
    budget, used, files = int(args.max_mb * 1e6), 0, 0
    for root in args.paths:
        root = Path(root)
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if used >= budget:
                break
            if not path.is_file() or path.suffix not in SUFFIXES or path.stat().st_size > 2_000_000:
                continue
            try:
                text = path.read_text(errors="ignore")
            except OSError:
                continue
            ids = torch.tensor(tok.encode(text, add_special_tokens=False), dtype=torch.int64)
            counts += torch.bincount(ids[ids < vocab], minlength=vocab)
            used += len(text)
            files += 1
    special = sorted({i for i in getattr(tok, "all_special_ids", []) if 0 <= i < vocab}
                     | {i for i in getattr(tok, "added_tokens_decoder", {}) if 0 <= i < vocab})
    order = torch.argsort(counts, descending=True, stable=True)
    seen = torch.zeros(vocab, dtype=torch.bool)
    seen[special] = True
    rank = torch.cat([torch.tensor(special, dtype=torch.int64), order[~seen[order]]])
    assert rank.numel() == vocab and rank.unique().numel() == vocab
    torch.save(rank, args.out)
    total = int(counts.sum())
    cum = counts[rank].cumsum(0).float() / max(total, 1)
    print(f"{files} files, {used / 1e6:.1f} MB, {total} tokens, {int((counts > 0).sum())} of {vocab} tokens seen, {len(special)} special")
    for n in (4096, 8192, 16384, 32768, 65536):
        print(f"  top {n:6d}: {float(cum[n - 1]) * 100:.2f}% of the corpus")


if __name__ == "__main__":
    main()
