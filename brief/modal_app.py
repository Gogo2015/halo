"""Run the budget eval and the pipeline smoke test on Modal, in Halo's public 1.3.0 image.

    modal run brief/modal_app.py::baseline                 # base model on eval_dev, 3 seeds
    modal run brief/modal_app.py::baseline --set eval_test # the headline set
    modal run brief/modal_app.py::smoke                    # 20 LoRA steps, then the eval on the adapter
    modal run brief/modal_app.py::train --completions <dirs under brief_eval> --config <yaml> --name <run>
                                        [--selection reliable]
    modal run brief/modal_app.py::regress [--adapter <path on the volume>]   # the regression check

Needs `modal setup`. No Hugging Face token: the model is public. The GPU type comes from
BRIEF_GPU (default H100). Results land on the Modal volume `halo-runs` under /mnt/halo/brief_eval.

The jobs run the Halo 1.3.0 that the image holds at /workspace. Only the brief/ folder is added to it.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

GPU = os.environ.get("BRIEF_GPU", "H100")
MODEL = "google/gemma-4-26B-A4B-it"
BRIEF = Path(__file__).resolve().parent

app = modal.App("halo-brief")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_dir(BRIEF, "/workspace/brief", ignore=["__pycache__", "*.pyc"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The model is public and not gated, so no token is needed. Set BRIEF_HF_SECRET=1 to attach one anyway
# (higher Hub rate limits, and needed later to push an adapter).
secrets = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("BRIEF_HF_SECRET") == "1" else []
common = {"image": image, "gpu": GPU, "volumes": {"/mnt/halo": volume}, "secrets": secrets}


def _run(cmd: list[str]) -> dict:
    """Run one command in /workspace, stream its output to the Modal log, and keep the tail."""
    import subprocess

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "brief_eval"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace", text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return {"cmd": cmd, "returncode": proc.wait(), "tail": "".join(lines[-80:])}


@app.function(timeout=90 * 60, **common)
def run_eval(argv: list[str]) -> dict:
    result = _run(["python", "brief/run_eval.py", *argv, "--out", "/mnt/halo/brief_eval"])
    volume.commit()
    return result


@app.function(timeout=90 * 60, **common)
def run_regress(argv: list[str]) -> dict:
    result = _run(["python", "brief/regress.py", *argv, "--out", "/mnt/halo/brief_regress"])
    volume.commit()
    return result


@app.function(timeout=90 * 60, **common)
def smoke_train(n_rows: int = 64, eval_limit: int = 24) -> list[dict]:
    """Tiny LoRA run on generated train-family rows (answer only), then the eval with and without the adapter."""
    import json
    import sys

    sys.path.insert(0, "/workspace")
    from brief.build_sets import TRAIN_SEED_START, build
    from brief.tasks import TRAIN_FAMILIES, make_items

    fixed = {i["hash"] for items in build().values() for i in items}
    rows = make_items(TRAIN_FAMILIES, TRAIN_SEED_START, per_cell=max(1, n_rows // 24), exclude=fixed)
    Path("/mnt/halo/data").mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/data/smoke_sft.jsonl").write_text("".join(
        json.dumps({"messages": [{"role": "user", "content": r["prompt"]},
                                 {"role": "assistant", "content": f"Answer: {r['answer']}"}]}) + "\n" for r in rows))

    out_dir = "/mnt/halo/checkpoints/brief-smoke"
    steps = [_run(["halo", "launch", "sft", "brief/configs/smoke-gemma4-26b-a4b-lora.yaml", "-n", "1",
                   f"--output_dir={out_dir}", "--report_to=none"])]
    volume.commit()
    if steps[-1]["returncode"] != 0:
        return steps
    adapters = sorted(Path(out_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    adapter = str(adapters[-1]) if adapters else out_dir
    shared = ["--model", MODEL, "--set", "eval_dev", "--limit", str(eval_limit), "--seeds", "0",
              "--out", "/mnt/halo/brief_eval/smoke"]
    steps.append(_run(["python", "brief/run_eval.py", *shared]))
    steps.append(_run(["python", "brief/run_eval.py", *shared, "--adapter", adapter]))
    volume.commit()
    return steps


@app.function(timeout=90 * 60, **common)
def finetune(completions: list[str], config: str, name: str, selection: str) -> list[dict]:
    """Build the SFT set from sampled completions on the volume, then one Halo SFT run on it. The CPU tests run
    first: they hold the check that a training row renders as the eval's prompt followed by the reply."""
    steps = [_run(["python", "-m", "pytest", "brief/tests", "-q", "-c", "/dev/null", "--rootdir", "/workspace"])]
    if steps[-1]["returncode"] == 0:
        steps.append(_run(["python", "brief/build_train.py", "--completions",
                           *(f"/mnt/halo/brief_eval/{d}" for d in completions),
                           "--out", f"/mnt/halo/data/{name}_sft.jsonl", "--selection", selection]))
    if steps[-1]["returncode"] == 0:
        steps.append(_run(["halo", "launch", "sft", config, "-n", "1",
                           f"--output_dir=/mnt/halo/checkpoints/{name}", "--report_to=none"]))
    volume.commit()
    return steps


def _report(steps: list[dict]) -> None:
    for step in steps:
        print("$", " ".join(step["cmd"]), "->", step["returncode"])
        print(step["tail"][-3000:])
    if any(step["returncode"] != 0 for step in steps):
        raise SystemExit(1)


@app.local_entrypoint()
def baseline(set: str = "eval_dev", seeds: str = "0,1,2", thinking: str = "on", effort: str = "none",
             limit: int = 0, batch_size: int = 16, max_new_tokens: int = 0, adapter: str = "",
             fresh_seed: int = -1, per_cell: int = 0, levels: str = "", families: str = "",
             system_prompt: str = "", ids: str = "") -> None:
    argv = ["--model", MODEL, "--set", set, "--seeds", *seeds.split(","), "--thinking", thinking,
            "--effort", effort, "--batch-size", str(batch_size)]
    if effort != "none":
        argv += ["--chat-template", "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"]
    if limit:
        argv += ["--limit", str(limit)]
    if max_new_tokens:
        argv += ["--max-new-tokens", str(max_new_tokens)]
    if adapter:
        argv += ["--adapter", adapter]
    if fresh_seed >= 0:
        argv += ["--fresh-seed", str(fresh_seed)]
    if per_cell:
        argv += ["--per-cell", str(per_cell)]
    if levels:
        argv += ["--levels", *levels.split(",")]
    if families:
        argv += ["--families", *families.split(",")]
    if system_prompt:
        argv += ["--system-prompt", system_prompt]
    if ids:
        argv += ["--ids", *ids.split(",")]
    result = run_eval.remote(argv)
    print(result["tail"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])


@app.local_entrypoint()
def regress(adapter: str = "") -> None:
    result = run_regress.remote(["--model", MODEL, *(["--adapter", adapter] if adapter else [])])
    print(result["tail"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])


@app.local_entrypoint()
def smoke() -> None:
    _report(smoke_train.remote())


@app.local_entrypoint()
def train(completions: str, config: str = "brief/configs/v1-gemma4-26b-a4b-lora.yaml", name: str = "brief-v1",
          selection: str = "shortest") -> None:
    """``completions``: comma-separated directory names under brief_eval/ on the volume. The config reads the
    SFT set from /mnt/halo/data/<name>_sft.jsonl."""
    _report(finetune.remote(completions.split(","), config, name, selection))
