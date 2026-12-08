"""Run brief/ training, vLLM sampling, evaluation, merging, and LoRA composition on Hugging Face Jobs.

Replaces Modal as the GPU backend using Halo's public 1.3.0 images on Hugging Face Jobs (default: 1x H200 141 GB)
and a private HF Storage Bucket mounted at ``/mnt/halo`` (same path layout as ``modal_app.py``).

Prerequisites:
    hf auth login                                  # token with job.write (and repo.write for Hub pushes)
    hf buckets create halo-runs --private          # once per account

Examples:
    # Preview any job spec without submitting (--dry-run):
    python brief/hf_jobs.py eval --model openai/gpt-oss-20b --set eval_dev --dry-run

    # Sample training problems or evaluate adapters through vLLM 0.32.0 on H200:
    python brief/hf_jobs.py served --model openai/gpt-oss-20b --set infamily_test --fresh-seed 5005 \
        --per-cell 30 --seeds 0,1,2 --settings low,low+sys,medium,medium+sys --prompt-preset step

    # Build dataset + train with Halo (sft, self-distill, or grpo/offline):
    python brief/hf_jobs.py train --method self-distill --config brief/configs/gptoss-v4-sdpg.yaml \
        --name gptoss-v4-sdpg

    # Merge a LoRA adapter to BF16 (on CPU RAM or GPU), or compose/soup two LoRAs on cheap CPU:
    python brief/hf_jobs.py merge --adapter /mnt/halo/checkpoints/gptoss-v4-sdpg/checkpoint-200 \
        --out /mnt/halo/checkpoints/gptoss-v4-stage1-merged
    python brief/hf_jobs.py compose --first /mnt/halo/checkpoints/a --second /mnt/halo/checkpoints/b \
        --out /mnt/halo/checkpoints/composed --weight-first 0.5 --weight-second 0.5
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_BUCKET = os.environ.get("BRIEF_HF_BUCKET", "Gogo2015/halo-runs")
DEFAULT_FLAVOR = os.environ.get("BRIEF_HF_FLAVOR", "h200")
DEFAULT_NAMESPACE = os.environ.get("BRIEF_HF_NAMESPACE", "")
DEFAULT_MODEL = "openai/gpt-oss-20b"
GEMMA_MODEL = "google/gemma-4-26B-A4B-it"
EFFORT_TEMPLATES = {GEMMA_MODEL: "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"}
SERVED_NAME = "served"

PROMPT_PRESETS = {
    "terse": "Use as few tokens as you can. Write only the calculations you need, with no explanation, then the answer line.",
    "step": "Solve concisely using only essential steps on short lines. No narration or filler. End with only the Answer line.",
    "direct": "Show only the essential steps on short lines, with no narration, then the Answer line.",
}

# $1 = model, $2 = JSON list of [script, *argv] invocations, $3 = extra vllm serve flags,
# $4 = JSON dict of {lora_name: adapter_path} (empty "{}" when serving bare model).
SERVE_SCRIPT = f"""
set -u
exec 2>&1
model=$1
runs_json=$2
extra_flags=$3
adapters_json=$4
[ "$extra_flags" = "none" ] && extra_flags=""
mkdir -p /mnt/halo/brief_eval /mnt/halo/brief_regress /mnt/halo/hf /tmp/hf_datasets

lora_flags=$(python3 -c '
import json, pathlib, sys
adapters = json.loads(sys.argv[1])
if not adapters:
    print("")
    sys.exit(0)
raw_rank = max(json.loads((pathlib.Path(p) / "adapter_config.json").read_text())["r"] for p in adapters.values())
ranks = next((v for v in (8, 16, 32, 64, 128, 256, 320, 512) if v >= raw_rank), raw_rank)
mods = " ".join(f"{{k}}={{v}}" for k, v in adapters.items())
print(f"--enable-lora --max-lora-rank {{ranks}} --max-loras {{len(adapters)}} --lora-modules {{mods}}")
' "$adapters_json")

vllm serve "$model" --served-model-name {SERVED_NAME} --port 8000 --dtype auto \\
    --enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.9 $extra_flags $lora_flags > /tmp/vllm.log 2>&1 &
server=$!
ready=0
for _ in $(seq 240); do
    sleep 10
    kill -0 $server 2>/dev/null || break
    if python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)" 2>/dev/null
    then ready=1; break; fi
done
if [ $ready = 0 ]; then tail -c 6000 /tmp/vllm.log; exit 1; fi
grep -E "vLLM API server version|moe|Model Runner" /tmp/vllm.log | head -8
cd /opt/brief_eval && python3 -c '
import json, subprocess, sys
model = sys.argv[1]
runs = json.loads(sys.argv[2])
codes = []
for entry in runs:
    script, argv = entry[0], entry[1:]
    cmd = ["python3", script, "--model", model, *argv]
    print("$", " ".join(cmd), flush=True)
    codes.append(subprocess.call(cmd))
sys.exit(max(codes) if codes else 0)
' "$model" "$runs_json"
status=$?
kill $server 2>/dev/null || true
sync /mnt/halo 2>/dev/null || true
exit $status
"""


def resolve_hf_bin() -> str:
    """Locate the ``hf`` CLI binary (checking ``BRIEF_HF_BIN``, sibling of ``sys.executable``, then ``PATH``)."""
    if env_bin := os.environ.get("BRIEF_HF_BIN"):
        return env_bin
    for name in ("hf.exe", "hf"):
        sibling = Path(sys.executable).resolve().parent / name
        if sibling.exists():
            return str(sibling)
    return shutil.which("hf") or "hf"


def relative_brief_mount(brief_dir: Path | None = None) -> str:
    """POSIX relative path for ``brief/`` (avoids Windows drive-letter colons in ``-v LOCAL:MOUNT:ro``)."""
    target = (brief_dir or Path(__file__).resolve().parent).resolve()
    try:
        rel = target.relative_to(Path.cwd().resolve()).as_posix()
        return f"./{rel}" if not rel.startswith(".") else rel
    except ValueError:
        return target.as_posix()


def resolve_system_prompt(system_prompt: str | None, preset: str | None) -> str | None:
    if system_prompt and preset:
        raise ValueError("Pass either --system-prompt or --prompt-preset, not both")
    if preset:
        return PROMPT_PRESETS[preset]
    return system_prompt


def build_hf_job_command(
    *,
    image: str,
    command: list[str],
    name: str,
    flavor: str,
    timeout: str,
    bucket: str,
    env: dict[str, str],
    brief_mount_target: str = "/workspace/brief",
    brief_local: str | None = None,
    detach: bool = True,
    hf_secret: bool = False,
    namespace: str = "",
    dry_run: bool = False,
    hf_bin: str | None = None,
) -> list[str]:
    """Assemble the exact ``hf jobs run`` argv list."""
    local_brief = brief_local or relative_brief_mount()
    cmd = [
        hf_bin or resolve_hf_bin(),
        "jobs",
        "run",
        "--name",
        name,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
    ]
    if namespace:
        cmd += ["--namespace", namespace]
    if detach and not dry_run:
        cmd.append("--detach")
    if dry_run:
        cmd.append("--dry-run")
    if hf_secret:
        cmd += ["--secrets", "HF_TOKEN"]
    for key, value in sorted(env.items()):
        cmd += ["-e", f"{key}={value}"]
    cmd += [
        "-v",
        f"{local_brief}:{brief_mount_target}:ro",
        "-v",
        f"hf://buckets/{bucket}:/mnt/halo",
        image,
        "--",
        *command,
    ]
    return cmd


def train_env() -> dict[str, str]:
    return {
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/tmp/hf",
        "HF_DATASETS_CACHE": "/tmp/hf_datasets",
        "TMPDIR": "/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    }


def vllm_env() -> dict[str, str]:
    return {
        "HF_HOME": "/tmp/hf",
        "HF_DATASETS_CACHE": "/tmp/hf_datasets",
        "TMPDIR": "/tmp",
    }


def _named_adapters(adapters_csv: str) -> dict[str, str]:
    if not adapters_csv:
        return {}
    out: dict[str, str] = {}
    for raw in adapters_csv.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" in item:
            name, path = item.split("=", 1)
            out[name.strip()] = path.strip()
        else:
            out["-".join(Path(item).parts[-2:])] = item
    return out


def build_eval_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    system_prompt = resolve_system_prompt(args.system_prompt, args.prompt_preset)
    argv = [
        "python",
        "brief/run_eval.py",
        "--model",
        args.model,
        "--set",
        args.set,
        "--seeds",
        *args.seeds.split(","),
        "--thinking",
        args.thinking,
        "--effort",
        args.effort,
        "--batch-size",
        str(args.batch_size),
        "--out",
        "/mnt/halo/brief_eval",
    ]
    if args.effort != "none" and args.model in EFFORT_TEMPLATES:
        argv += ["--chat-template", EFFORT_TEMPLATES[args.model]]
    if args.adapter:
        argv += ["--adapter", args.adapter]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.max_new_tokens:
        argv += ["--max-new-tokens", str(args.max_new_tokens)]
    if args.fresh_seed is not None:
        argv += ["--fresh-seed", str(args.fresh_seed)]
    if args.per_cell:
        argv += ["--per-cell", str(args.per_cell)]
    if args.levels:
        argv += ["--levels", *args.levels.split(",")]
    if args.families:
        argv += ["--families", *args.families.split(",")]
    if system_prompt:
        argv += ["--system-prompt", system_prompt]
    if args.run_name:
        argv += ["--name", args.run_name]
    shell = f"mkdir -p /mnt/halo/brief_eval /mnt/halo/hf /tmp/hf_datasets && {shlex.join(argv)}"
    return TRAIN_IMAGE, ["bash", "-lc", shell], train_env(), "/workspace/brief"


def build_served_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    system_prompt = resolve_system_prompt(args.system_prompt, args.prompt_preset)
    shared = [
        "--set",
        args.set,
        "--seeds",
        *args.seeds.split(","),
        "--batch-size",
        str(args.requests_in_flight),
        "--out",
        "/mnt/halo/brief_eval",
    ]
    if args.fresh_seed is not None:
        shared += ["--fresh-seed", str(args.fresh_seed)]
    if args.per_cell:
        shared += ["--per-cell", str(args.per_cell)]
    if args.limit:
        shared += ["--limit", str(args.limit)]
    if args.max_new_tokens:
        shared += ["--max-new-tokens", str(args.max_new_tokens)]
    if args.levels:
        shared += ["--levels", *args.levels.split(",")]
    if args.families:
        shared += ["--families", *args.families.split(",")]

    if args.settings:
        base_runs = [
            [
                *shared,
                "--backend",
                "served_raw",
                "--effort",
                setting.removesuffix("+sys"),
                *(["--system-prompt", system_prompt] if setting.endswith("+sys") else []),
            ]
            for setting in args.settings.split(",")
        ]
    else:
        base_runs = [
            [
                *shared,
                "--backend",
                "served_raw" if args.thinking == "on" else "served",
                "--thinking",
                args.thinking,
                *(["--system-prompt", system_prompt] if system_prompt else []),
            ]
        ]

    adapters = _named_adapters(args.adapters)
    # vLLM's Triton MXFP4 kernel for gpt-oss refuses LoRA adapters; omit --moe-backend triton when serving LoRAs.
    extra_flags = "none" if (adapters and "gpt-oss" in args.model.lower()) else "--moe-backend triton"
    if adapters:
        runs = [
            ["brief/run_eval.py", *run, "--served-model", name, "--name", name]
            for name in adapters
            for run in base_runs
        ]
    else:
        runs = [["brief/run_eval.py", *run, "--served-model", SERVED_NAME] for run in base_runs]

    cmd = ["bash", "-c", SERVE_SCRIPT, "serve", args.model, json.dumps(runs), extra_flags, json.dumps(adapters)]
    return VLLM_IMAGE, cmd, vllm_env(), "/opt/brief_eval/brief"


def build_served_batch_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    runs = json.loads(Path(args.runs_file).read_text(encoding="utf-8")) if args.runs_file else json.loads(args.runs_json)
    adapters = _named_adapters(args.adapters)
    extra_flags = "none" if (adapters and "gpt-oss" in args.model.lower()) else "--moe-backend triton"
    cmd = ["bash", "-c", SERVE_SCRIPT, "serve", args.model, json.dumps(runs), extra_flags, json.dumps(adapters)]
    return VLLM_IMAGE, cmd, vllm_env(), "/opt/brief_eval/brief"


def build_regress_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    system_prompt = resolve_system_prompt(args.system_prompt, args.prompt_preset)
    base_argv = [
        "--public-items",
        str(args.public_items),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--batch-size",
        str(args.batch_size),
        "--effort",
        args.effort,
        "--out",
        args.out_dir,
    ]
    if args.public_cache:
        base_argv += ["--public-cache", args.public_cache]
    if args.kinds:
        base_argv += ["--kinds", *args.kinds.split(",")]
    if system_prompt:
        base_argv += ["--system-prompt", system_prompt]
    if args.thinking_on_items >= 0:
        base_argv += ["--thinking-on-items", str(args.thinking_on_items)]

    if args.backend == "served_raw":
        adapters = _named_adapters(args.adapters)
        extra_flags = "none" if (adapters and "gpt-oss" in args.model.lower()) else "--moe-backend triton"
        runs = []
        if args.include_base or not adapters:
            runs.append(["brief/regress.py", *base_argv, "--backend", "served_raw", "--served-model", SERVED_NAME])
        for name in adapters:
            runs.append(["brief/regress.py", *base_argv, "--backend", "served_raw", "--served-model", name, "--name", name])
        cmd = ["bash", "-c", SERVE_SCRIPT, "serve", args.model, json.dumps(runs), extra_flags, json.dumps(adapters)]
        return VLLM_IMAGE, cmd, vllm_env(), "/opt/brief_eval/brief"

    argv = ["python", "brief/regress.py", "--model", args.model, *base_argv]
    if args.adapter:
        argv += ["--adapter", args.adapter]
    shell = f"mkdir -p {shlex.quote(args.out_dir)} /tmp/hf /tmp/hf_datasets && {shlex.join(argv)}"
    return TRAIN_IMAGE, ["bash", "-lc", shell], train_env(), "/workspace/brief"


def build_train_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    out_dir = f"/mnt/halo/checkpoints/{args.name}"
    parts = ["set -e", "mkdir -p /mnt/halo/checkpoints /mnt/halo/data /mnt/halo/hf /tmp/hf_datasets"]
    if not args.skip_tests:
        parts.append("python -m pytest brief/tests -q -c /dev/null --rootdir /workspace")
    if args.build_args:
        parts.append(f"python brief/build_train.py {args.build_args}")
    if args.overwrite:
        parts.append(f"rm -rf {shlex.quote(out_dir)}")
    launch = [
        "halo",
        "launch",
        args.method,
        args.config,
        "-n",
        "1",
        f"--output_dir={out_dir}",
        "--report_to=none",
        *(f"--{ov}" for ov in args.override),
    ]
    parts.append(shlex.join(launch))
    return TRAIN_IMAGE, ["bash", "-lc", " && ".join(parts)], train_env(), "/workspace/brief"


def build_merge_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    merge_cmd = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        args.adapter,
        "--output_dir",
        args.out,
    ]
    if args.streaming:
        merge_cmd.append("--streaming")
    parts = ["set -e", "mkdir -p /mnt/halo/checkpoints /mnt/halo/hf", shlex.join(merge_cmd)]
    if args.restore_template_from:
        restore = (
            "python -c "
            + shlex.quote(
                "import shutil, sys; from pathlib import Path; from huggingface_hub import hf_hub_download; "
                "shutil.copy(hf_hub_download(sys.argv[1], 'chat_template.jinja'), Path(sys.argv[2]) / 'chat_template.jinja')"
            )
            + f" {shlex.quote(args.restore_template_from)} {shlex.quote(args.out)}"
        )
        parts.append(restore)
    return TRAIN_IMAGE, ["bash", "-lc", " && ".join(parts)], train_env(), "/workspace/brief"


def build_compose_spec(args: argparse.Namespace) -> tuple[str, list[str], dict[str, str], str]:
    cmd = [
        "python",
        "brief/compose_lora.py",
        "--first",
        args.first,
        "--second",
        args.second,
        "--out",
        args.out,
        "--weight-first",
        str(args.weight_first),
        "--weight-second",
        str(args.weight_second),
    ]
    shell = f"mkdir -p /mnt/halo/checkpoints && {shlex.join(cmd)}"
    return TRAIN_IMAGE, ["bash", "-lc", shell], train_env(), "/workspace/brief"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)

    def add_common(p: argparse.ArgumentParser, default_flavor: str = DEFAULT_FLAVOR, default_timeout: str = "2h"):
        p.add_argument("--name", default=None, help="HF Job name")
        p.add_argument("--flavor", default=default_flavor, help=f"HF hardware flavor (default: {default_flavor})")
        p.add_argument("--timeout", default=default_timeout, help=f"Job timeout (default: {default_timeout})")
        p.add_argument("--bucket", default=DEFAULT_BUCKET, help=f"HF Storage Bucket (default: {DEFAULT_BUCKET})")
        p.add_argument(
            "--namespace",
            default=DEFAULT_NAMESPACE,
            help="HF org/user namespace billed for compute (default: active user or BRIEF_HF_NAMESPACE)",
        )
        p.add_argument("--wait", action="store_true", help="Attach to job logs instead of --detach")
        p.add_argument("--hf-secret", action="store_true", help="Attach HF_TOKEN secret inside container")
        p.add_argument("--dry-run", action="store_true", help="Print resolved hf jobs run command without submitting")

    p_eval = sub.add_parser("eval", help="Run brief/run_eval.py on HF transformers backend")
    add_common(p_eval)
    p_eval.add_argument("--model", default=DEFAULT_MODEL)
    p_eval.add_argument("--adapter", default="")
    p_eval.add_argument("--set", default="eval_dev", choices=["eval_dev", "eval_test", "infamily_test"])
    p_eval.add_argument("--seeds", default="0,1,2")
    p_eval.add_argument("--thinking", default="on", choices=["on", "off"])
    p_eval.add_argument("--effort", default="none", choices=["none", "low", "medium", "high"])
    p_eval.add_argument("--batch-size", type=int, default=120)
    p_eval.add_argument("--max-new-tokens", type=int, default=0)
    p_eval.add_argument("--limit", type=int, default=0)
    p_eval.add_argument("--fresh-seed", type=int, default=None)
    p_eval.add_argument("--per-cell", type=int, default=0)
    p_eval.add_argument("--levels", default="")
    p_eval.add_argument("--families", default="")
    p_eval.add_argument("--system-prompt", default=None)
    p_eval.add_argument("--prompt-preset", default=None, choices=sorted(PROMPT_PRESETS))
    p_eval.add_argument("--run-name", default=None, help="Optional --name override passed to brief/run_eval.py")

    p_srv = sub.add_parser("served", help="Run vLLM 0.32.0 sampling or evaluation on H200")
    add_common(p_srv)
    p_srv.add_argument("--model", default=DEFAULT_MODEL)
    p_srv.add_argument("--adapters", default="", help="Comma-separated LoRA dirs on /mnt/halo")
    p_srv.add_argument("--set", default="eval_dev", choices=["eval_dev", "eval_test", "infamily_test"])
    p_srv.add_argument("--seeds", default="0,1,2")
    p_srv.add_argument("--thinking", default="on", choices=["on", "off"])
    p_srv.add_argument("--settings", default="", help="Comma-separated efforts e.g. low,low+sys,medium,medium+sys")
    p_srv.add_argument("--requests-in-flight", type=int, default=96)
    p_srv.add_argument("--max-new-tokens", type=int, default=0)
    p_srv.add_argument("--limit", type=int, default=0)
    p_srv.add_argument("--fresh-seed", type=int, default=None)
    p_srv.add_argument("--per-cell", type=int, default=0)
    p_srv.add_argument("--levels", default="")
    p_srv.add_argument("--families", default="")
    p_srv.add_argument("--system-prompt", default=None)
    p_srv.add_argument("--prompt-preset", default=None, choices=sorted(PROMPT_PRESETS))

    p_sb = sub.add_parser("served-batch", help="Run a JSON batch of [script, *argv] invocations on one warm vLLM server")
    add_common(p_sb)
    p_sb.add_argument("--model", default=DEFAULT_MODEL)
    p_sb.add_argument("--adapters", default="", help="Comma-separated LoRA dirs on /mnt/halo")
    p_sb.add_argument("--runs-file", default="", help="Path to JSON file listing [script, *argv] entries")
    p_sb.add_argument("--runs-json", default="", help="Inline JSON string listing [script, *argv] entries")

    p_reg = sub.add_parser("regress", help="Run brief/regress.py (HF or fast vLLM served_raw)")
    add_common(p_reg)
    p_reg.add_argument("--model", default=DEFAULT_MODEL)
    p_reg.add_argument("--adapter", default="")
    p_reg.add_argument("--adapters", default="", help="Comma-separated LoRA dirs for --backend served_raw")
    p_reg.add_argument("--include-base", action="store_true", help="Also score the base model alongside --adapters")
    p_reg.add_argument("--backend", default="hf", choices=["hf", "served_raw"])
    p_reg.add_argument("--effort", default="none", choices=["none", "low", "medium", "high"])
    p_reg.add_argument("--public-items", type=int, default=500)
    p_reg.add_argument("--public-cache", default="", help="Cached JSONL from --dump-public-cache (for vLLM image)")
    p_reg.add_argument("--out-dir", default="/mnt/halo/brief_regress")
    p_reg.add_argument("--max-new-tokens", type=int, default=1024)
    p_reg.add_argument("--batch-size", type=int, default=128)
    p_reg.add_argument("--kinds", default="")
    p_reg.add_argument("--thinking-on-items", type=int, default=-1)
    p_reg.add_argument("--system-prompt", default=None)
    p_reg.add_argument("--prompt-preset", default=None, choices=sorted(PROMPT_PRESETS))

    p_tr = sub.add_parser("train", help="Run CPU tests, optional build_train.py, and halo launch <method>")
    add_common(p_tr, default_timeout="4h")
    p_tr.add_argument("--method", required=True, choices=["sft", "self-distill", "grpo/offline"])
    p_tr.add_argument("--config", required=True, help="YAML config path inside workspace (e.g. brief/configs/...)")
    p_tr.add_argument("--build-args", default="", help="Optional raw args for brief/build_train.py before training")
    p_tr.add_argument("--override", action="append", default=[], help="key=value override passed to halo launch")
    p_tr.add_argument("--overwrite", action="store_true", help="Delete existing /mnt/halo/checkpoints/<name> first")
    p_tr.add_argument("--skip-tests", action="store_true", help="Skip pytest brief/tests preflight")

    p_mg = sub.add_parser("merge", help="Merge a LoRA adapter into a standalone BF16 checkpoint")
    add_common(p_mg, default_flavor="cpu-performance", default_timeout="2h")
    p_mg.add_argument("--adapter", required=True, help="Adapter directory on /mnt/halo")
    p_mg.add_argument("--out", required=True, help="Merged checkpoint output directory on /mnt/halo")
    p_mg.add_argument("--streaming", action="store_true", help="Use Halo shard-by-shard streaming merge")
    p_mg.add_argument(
        "--restore-template-from",
        default="",
        help="Optional Hub model ID to copy chat_template.jinja from (needed for Gemma custom training templates)",
    )

    p_cp = sub.add_parser("compose", help="Compose or weight-soup two PEFT LoRA adapters on cheap CPU")
    add_common(p_cp, default_flavor="cpu-upgrade", default_timeout="30m")
    p_cp.add_argument("--first", required=True)
    p_cp.add_argument("--second", required=True)
    p_cp.add_argument("--out", required=True)
    p_cp.add_argument("--weight-first", type=float, default=1.0)
    p_cp.add_argument("--weight-second", type=float, default=1.0)

    return ap


BUILDERS = {
    "eval": build_eval_spec,
    "served": build_served_spec,
    "served-batch": build_served_batch_spec,
    "regress": build_regress_spec,
    "train": build_train_spec,
    "merge": build_merge_spec,
    "compose": build_compose_spec,
}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.action == "train" and not args.name:
        raise SystemExit("train requires --name (sets /mnt/halo/checkpoints/<name> and the job name)")
    job_name = args.name or f"brief-{args.action}"
    image, command, env, brief_target = BUILDERS[args.action](args)
    hf_cmd = build_hf_job_command(
        image=image,
        command=command,
        name=job_name,
        flavor=args.flavor,
        timeout=args.timeout,
        bucket=args.bucket,
        env=env,
        brief_mount_target=brief_target,
        detach=not args.wait,
        hf_secret=args.hf_secret,
        namespace=args.namespace,
        dry_run=args.dry_run,
    )
    print("$", " ".join(hf_cmd), flush=True)
    if args.dry_run:
        return
    raise SystemExit(subprocess.call(hf_cmd))


if __name__ == "__main__":
    main()
