"""Pretokenize ClimbMix shards with the Qwen tokenizer for the swap study."""

import argparse
import glob
import os

import pyarrow.parquet as pq
import torch

CLIMBMIX_DIR = os.path.expanduser("~/.cache/nanochat/base_data_climbmix")
DEFAULT_OUT = os.path.expanduser("~/.cache/qwen_swap")
EOS_FALLBACK = 151643


def list_shards():
    files = sorted(
        f for f in glob.glob(os.path.join(CLIMBMIX_DIR, "*.parquet"))
        if not f.endswith(".tmp")
    )
    if not files:
        raise SystemExit(f"no parquet shards in {CLIMBMIX_DIR}")
    # nanochat convention: the last shard is the validation split.
    return files[:-1], files[-1:]


def _iter_text_batches(files, batch_size=512):
    for fp in files:
        pf = pq.ParquetFile(fp)
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column("text").to_pylist()
            for i in range(0, len(texts), batch_size):
                yield texts[i:i + batch_size]


def build_tokens(tokenizer, files, max_tokens, log_every=1_000_000):
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = EOS_FALLBACK
    ids = []
    for texts in _iter_text_batches(files):
        for enc in tokenizer(texts, add_special_tokens=False)["input_ids"]:
            ids.extend(enc)
            ids.append(eos)
        if len(ids) >= max_tokens:
            break
        if len(ids) // log_every != (len(ids) - 1) // log_every:
            print(f"  tokenized {len(ids):,} tokens")
    return torch.tensor(ids[:max_tokens], dtype=torch.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--train-tokens", type=int, default=10_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    train_files, val_files = list_shards()

    for split, files, n in (
        ("train", train_files, args.train_tokens),
        ("val", val_files, args.val_tokens),
    ):
        print(f"building {split} ({n:,} tokens) from {len(files)} shard(s)")
        tokens = build_tokens(tok, files, n)
        path = os.path.join(args.out_dir, f"{split}.pt")
        torch.save(tokens, path)
        print(f"  saved {path} ({tokens.numel():,} tokens)")


if __name__ == "__main__":
    main()
