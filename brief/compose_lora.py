"""Compose two same-target PEFT LoRA adapters (Stage 1 + Stage 2 on merged Stage 1) into one exact PEFT adapter.

    python brief/compose_lora.py --first <stage1_adapter> --second <stage2_adapter> --out <composed_adapter>

Because ``W + s1 * B1 @ A1 + s2 * B2 @ A2 = W + s * [B1, B2] @ [A1; A2]`` whenever ``s1 == s2 == alpha / r``
(and when scales differ, folding ``sqrt(s_i / s)`` into ``A_i, B_i`` makes the identity exact for any ``r, alpha``),
the composed adapter attaches directly to the unmodified base model in stock PEFT and vLLM.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def compose_state_dicts(
    first_sd: dict[str, torch.Tensor],
    second_sd: dict[str, torch.Tensor],
    first_cfg: dict,
    second_cfg: dict,
    *,
    weight_first: float = 1.0,
    weight_second: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Return ``(composed_tensors, composed_config)`` whose LoRA delta equals
    ``weight_first * delta_first + weight_second * delta_second``."""
    if sorted(first_sd) != sorted(second_sd):
        raise ValueError("Stage 1 and Stage 2 adapters do not have identical tensor keys")
    if weight_first < 0 or weight_second < 0:
        raise ValueError("Adapter composition weights must be non-negative")
    r1, a1 = int(first_cfg["r"]), float(first_cfg["lora_alpha"])
    r2, a2 = int(second_cfg["r"]), float(second_cfg["lora_alpha"])
    s1 = a1 / (math.sqrt(r1) if first_cfg.get("use_rslora") else r1)
    s2 = a2 / (math.sqrt(r2) if second_cfg.get("use_rslora") else r2)
    r_out = r1 + r2
    a_out = s1 * r_out
    scale1 = math.sqrt(weight_first)
    scale2 = math.sqrt(weight_second * s2 / s1)

    composed: dict[str, torch.Tensor] = {}
    for key in sorted(first_sd):
        t1, t2 = first_sd[key], second_sd[key]
        if ".lora_A." in key:
            if t1.shape[1] != t2.shape[1]:
                raise ValueError(f"{key}: shape mismatch {tuple(t1.shape)} vs {tuple(t2.shape)}")
            t1_scaled = (t1.float() * scale1).to(t1.dtype) if scale1 != 1.0 else t1
            t2_scaled = (t2.float() * scale2).to(t1.dtype) if scale2 != 1.0 else t2.to(t1.dtype)
            composed[key] = torch.cat([t1_scaled, t2_scaled], dim=0).contiguous()
        elif ".lora_B." in key:
            if t1.shape[0] != t2.shape[0]:
                raise ValueError(f"{key}: shape mismatch {tuple(t1.shape)} vs {tuple(t2.shape)}")
            t1_scaled = (t1.float() * scale1).to(t1.dtype) if scale1 != 1.0 else t1
            t2_scaled = (t2.float() * scale2).to(t1.dtype) if scale2 != 1.0 else t2.to(t1.dtype)
            composed[key] = torch.cat([t1_scaled, t2_scaled], dim=1).contiguous()
        else:
            raise ValueError(f"Unsupported non-LoRA adapter key: {key}")

    cfg_out = dict(first_cfg)
    cfg_out["r"] = r_out
    cfg_out["lora_alpha"] = int(round(a_out)) if abs(a_out - round(a_out)) < 1e-6 else a_out
    cfg_out["use_rslora"] = False
    cfg_out["lora_dropout"] = 0.0
    return composed, cfg_out


def compose_adapters(
    first_dir: Path,
    second_dir: Path,
    out_dir: Path,
    *,
    weight_first: float = 1.0,
    weight_second: float = 1.0,
) -> dict:
    """Load two PEFT LoRA directories, compose them into ``out_dir``, and return the composed adapter config."""
    first_cfg = json.loads((first_dir / "adapter_config.json").read_text(encoding="utf-8"))
    second_cfg = json.loads((second_dir / "adapter_config.json").read_text(encoding="utf-8"))
    first_sd = load_file(str(first_dir / "adapter_model.safetensors"))
    second_sd = load_file(str(second_dir / "adapter_model.safetensors"))
    composed_sd, composed_cfg = compose_state_dicts(
        first_sd, second_sd, first_cfg, second_cfg, weight_first=weight_first, weight_second=weight_second
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed_sd, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(composed_cfg, indent=2) + "\n", encoding="utf-8")
    for extra in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja", "processor_config.json"):
        src = second_dir / extra if (second_dir / extra).exists() else first_dir / extra
        if src.exists():
            shutil.copy2(src, out_dir / extra)
    return composed_cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", required=True, help="First PEFT adapter directory (trained on base model)")
    ap.add_argument("--second", required=True, help="Second PEFT adapter directory")
    ap.add_argument("--out", required=True, help="Output directory for composed single PEFT adapter on base model")
    ap.add_argument("--weight-first", type=float, default=1.0, help="Scalar weight on first adapter delta")
    ap.add_argument("--weight-second", type=float, default=1.0, help="Scalar weight on second adapter delta")
    args = ap.parse_args()
    cfg = compose_adapters(
        Path(args.first),
        Path(args.second),
        Path(args.out),
        weight_first=args.weight_first,
        weight_second=args.weight_second,
    )
    print(
        json.dumps(
            {
                "out": args.out,
                "base_model_name_or_path": cfg.get("base_model_name_or_path"),
                "r": cfg["r"],
                "lora_alpha": cfg["lora_alpha"],
                "weight_first": args.weight_first,
                "weight_second": args.weight_second,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
