"""Prepare a Qwen3.5 / Qwen3.6 checkpoint view with LOrE delimiter special tokens.

Adds `<direction>`, `</direction>`, `<summary>`, and `</summary>` to the
tokenizer without resizing the model embedding table (Qwen3.5/3.6 checkpoints
already have spare vocabulary slots) and symlinks the base weights into the
output directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

LORE_SPECIAL_TOKENS = (
    "<direction>",
    "</direction>",
    "<summary>",
    "</summary>",
)


def prepare_tokenizer(base_model: str | Path, output_dir: str | Path) -> dict:
    base = Path(base_model).resolve()
    out = Path(output_dir)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    config = AutoConfig.from_pretrained(base, trust_remote_code=True)

    added = tokenizer.add_special_tokens({"additional_special_tokens": list(LORE_SPECIAL_TOKENS)})
    text_cfg = getattr(config, "text_config", config)
    vocab_size = getattr(text_cfg, "vocab_size", None)
    if vocab_size is not None and len(tokenizer) > vocab_size:
        raise ValueError(
            f"Tokenizer size ({len(tokenizer)}) exceeds model vocab_size ({vocab_size}); "
            "resizing embeddings would be required."
        )

    token_ids = {tok: tokenizer.convert_tokens_to_ids(tok) for tok in LORE_SPECIAL_TOKENS}
    manifest = {
        "base": str(base),
        "added_count": added,
        "token_ids": token_ids,
        "vocab_size": vocab_size,
        "tokenizer_size": len(tokenizer),
        "resized_embeddings": False,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=False)
    tokenizer.save_pretrained(tmp)
    for src in base.iterdir():
        if src.is_file() and not (tmp / src.name).exists() and not src.name.startswith("tokenizer"):
            (tmp / src.name).symlink_to(src.resolve())
    (tmp / "lore_tokenizer_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Local base HF checkpoint directory.")
    parser.add_argument("--output", required=True, help="Output directory with updated tokenizer + weight symlinks.")
    args = parser.parse_args()
    print(json.dumps(prepare_tokenizer(args.base, args.output), indent=2))


if __name__ == "__main__":
    main()
