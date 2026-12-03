#!/usr/bin/env python3
"""Compile one shuffled, fixed-length RainPocket SFT mixture.

input_ids.bin and loss_mask.bin are row-major arrays shaped by manifest.json.
Read tokens as uint16 and derive labels with where(loss_mask, input_ids, -100).
"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.sft_data import (
    assistant_mask_template, pad_sft_row, prepare_sft_sources, record_sft_row, select_sft_rows, token_budget,
)


DEFAULT_SEQUENCE_LENGTH = 4_096


def interleave_identity(path, dtype, width, corpus_rows, identity_rows):
    """Spread the appended identity rows across the actual corpus size."""
    row_bytes = np.dtype(dtype).itemsize * width
    with path.open("r+b") as file:
        file.seek(corpus_rows * row_bytes)
        identity = file.read(identity_rows * row_bytes)
        end = corpus_rows
        for index in range(identity_rows - 1, -1, -1):
            position = (2 * index + 1) * corpus_rows // (2 * identity_rows)
            while end > position:
                start = max(position, end - 1024)
                file.seek(start * row_bytes)
                block = file.read((end - start) * row_bytes)
                file.seek((start + index + 1) * row_bytes)
                file.write(block)
                end = start
            file.seek((position + index) * row_bytes)
            file.write(identity[index * row_bytes:(index + 1) * row_bytes])


def compile_sft(data_dir, output_dir, tokenizer, *, tokens, seq_length, seed):
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    if seq_length < 2 or not tokenizer.is_fast or tokenizer.pad_token_id is None:
        raise ValueError("Requires sequence length >= 2 and a fast tokenizer with PAD")
    if len(tokenizer) > 65536 or max(tokenizer.get_vocab().values()) > 65535:
        raise ValueError("Vocabulary does not fit uint16")

    template = assistant_mask_template(tokenizer.get_chat_template())
    sources, source_groups, identity, stats = prepare_sft_sources(
        data_dir, tokenizer, template, tokens, seq_length, seed,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-", dir=output_dir.parent) as directory:
        staging = Path(directory) / "compiled"
        staging.mkdir()
        with (staging / "input_ids.bin").open("wb") as inputs, (staging / "loss_mask.bin").open("wb") as masks:
            def write(item):
                input_row, mask_row = pad_sft_row(item, seq_length, tokenizer.pad_token_id)
                inputs.write(input_row.tobytes())
                masks.write(mask_row.tobytes())

            exhausted = select_sft_rows(
                sources, source_groups, tokenizer, template, seq_length, seed, stats,
                write=lambda _source, _offset, item: write(item),
            )
            for item in identity:
                write(item)
                record_sft_row(stats["self"], item)

        rows = sum(group["rows"] for group in stats.values())
        for filename, dtype in (("input_ids.bin", "<u2"), ("loss_mask.bin", "u1")):
            interleave_identity(staging / filename, dtype, seq_length, rows - len(identity), len(identity))
        supervised_tokens = sum(group["supervised_tokens"] for group in stats.values())
        manifest = dict(
            layout="rainpocket_sft_fixed", sequence_length=seq_length, rows=rows, seed=seed,
            tokenizer_vocab_size=len(tokenizer), pad_token_id=tokenizer.pad_token_id,
            target_supervised_tokens=tokens,
            supervised_tokens=supervised_tokens, supervised_token_shortfall=tokens - supervised_tokens,
            exhausted_groups=exhausted,
            input_tokens=sum(group["input_tokens"] for group in stats.values()),
            truncated_rows=sum(group["truncated_rows"] for group in stats.values()),
            rows_over_8k=sum(group["rows_over_8k"] for group in stats.values()),
            max_input_length=max(group["max_input_length"] for group in stats.values()),
            padded_positions=rows * seq_length - sum(group["input_tokens"] for group in stats.values()),
            files={"input_ids": "input_ids.bin", "loss_mask": "loss_mask.bin"},
            dtypes={"input_ids": "<u2", "loss_mask": "u1"}, groups=stats,
        )
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(f"[Done] {rows:,} rows, {manifest['supervised_tokens']:,} supervised tokens -> {output_dir}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/sft")
    parser.add_argument("--output-dir", type=Path, help="compiled output directory (default data/sft/compiled_4k_trunc at 4096 tokens)")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "minirain_tokenizer")
    parser.add_argument("--tokens", type=token_budget, default=200_000_000, help="supervised token cap (default 200M)")
    parser.add_argument("--seq-length", type=int, default=DEFAULT_SEQUENCE_LENGTH,
                        help="truncate or right-pad to this length (default %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="document shuffle seed")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = ROOT / "data/sft" / ("compiled_4k_trunc" if args.seq_length == DEFAULT_SEQUENCE_LENGTH else "compiled")
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer.resolve()), use_fast=True, local_files_only=True)
    try:
        compile_sft(args.data_dir, output_dir, tokenizer,
                    tokens=args.tokens, seq_length=args.seq_length, seed=args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"SFT compile failed: {exc}\n")


if __name__ == "__main__":
    main()
