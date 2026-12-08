"""Weight-space linear interpolation (LoRA soup) between two compatible PEFT adapters."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a weight-space LoRA soup: alpha * A + (1 - alpha) * B.")
    parser.add_argument("--a", type=Path, required=True, help="Adapter A directory (e.g. Stage 1 SFT).")
    parser.add_argument("--b", type=Path, required=True, help="Adapter B directory (e.g. Stage 2 GRPO).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight on adapter A (default 0.5).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for souped adapter.")
    args = parser.parse_args()

    w_a = load_file(str(args.a / "adapter_model.safetensors"))
    w_b = load_file(str(args.b / "adapter_model.safetensors"))
    if set(w_a.keys()) != set(w_b.keys()):
        raise ValueError("Adapter tensor keys do not match")

    merged = {
        k: (args.alpha * w_a[k].float() + (1.0 - args.alpha) * w_b[k].float()).to(w_a[k].dtype)
        for k in w_a
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for cfg in ("adapter_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = args.a / cfg
        if src.is_file():
            shutil.copy2(src, args.out / cfg)
    save_file(merged, str(args.out / "adapter_model.safetensors"))
    print(f"Wrote LoRA soup ({args.alpha:.2f}*A + {1.0 - args.alpha:.2f}*B) -> {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
