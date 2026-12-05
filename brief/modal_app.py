"""Run the budget eval and the pipeline smoke test on Modal, in Halo's public 1.3.0 image.

    modal run brief/modal_app.py::baseline                 # base model on eval_dev, 3 seeds
    modal run brief/modal_app.py::baseline --set eval_test # the headline set
    modal run brief/modal_app.py::smoke                    # 20 LoRA steps, then the eval on the adapter
    modal run brief/modal_app.py::train --completions <dirs under brief_eval> --config <yaml> --name <run>
                                        [--selection reliable] [--seeds 0,1]
    modal run brief/modal_app.py::regress [--adapter <path on the volume>]   # the regression check
    modal run brief/modal_app.py::merge --adapter <path on the volume> --out <path on the volume>
    modal run brief/modal_app.py::served [--model <merged checkpoint>]   # the eval through vLLM

Needs `modal setup`. No Hugging Face token: the model is public. The GPU type comes from
BRIEF_GPU (default H100). Results land on the Modal volume `halo-runs` under /mnt/halo/brief_eval.

The jobs run the Halo 1.3.0 that the image holds at /workspace. Only the brief/ folder is added to it.
`served` runs in Halo's vLLM image instead, as a Modal sandbox: it starts the server, then points run_eval.py
at it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

GPU = os.environ.get("BRIEF_GPU", "H100")
MODEL = "google/gemma-4-26B-A4B-it"
# Gemma 4's own template renders no reasoning-effort line, so an effort needs Halo's. gpt-oss's own renders one.
EFFORT_TEMPLATES = {MODEL: "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"}
BRIEF = Path(__file__).resolve().parent
SERVED_NAME = "served"  # the name the vLLM server answers to

app = modal.App("halo-brief")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(BRIEF, "/workspace/brief", ignore=["__pycache__", "*.pyc"])
)
# The served check runs in Halo's vLLM image as a sandbox: a Modal function cannot start there, because the
# image's interpreter does not hold Modal's client. The image is pulled only when `served` runs. Its PYTHONPATH
# loads Halo's vLLM patches, so brief/ goes beside it and not on it.
serve_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"],
    )
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(BRIEF, "/opt/brief_eval/brief", ignore=["__pycache__", "*.pyc"])
)
# $1 is the model, the rest goes to run_eval.py. The server is launched as Halo's compose file launches it.
SERVE_SCRIPT = f"""
exec 2>&1
model=$1; shift
mkdir -p /mnt/halo/brief_eval
vllm serve "$model" --served-model-name {SERVED_NAME} --port 8000 --dtype auto --moe-backend triton \\
    --enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.9 > /tmp/vllm.log 2>&1 &
server=$!
ready=0
for _ in $(seq 240); do  # the weights take minutes to load
    sleep 10
    kill -0 $server 2>/dev/null || break
    if python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)" 2>/dev/null
    then ready=1; break; fi
done
if [ $ready = 0 ]; then tail -c 6000 /tmp/vllm.log; exit 1; fi
grep -E "vLLM API server version|moe|Model Runner" /tmp/vllm.log | head -8
cd /opt/brief_eval && python3 brief/run_eval.py --model "$model" --backend served --served-model {SERVED_NAME} \\
    "$@" --out /mnt/halo/brief_eval
status=$?
kill $server
sync /mnt/halo
exit $status
"""
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The model is public and not gated, so no token is needed. Set BRIEF_HF_SECRET=1 to attach one anyway
# (higher Hub rate limits, and needed later to push an adapter).
secrets = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("BRIEF_HF_SECRET") == "1" else []
common = {"image": image, "gpu": GPU, "volumes": {"/mnt/halo": volume}, "secrets": secrets}


def _run(cmd: list[str], cwd: str = "/workspace") -> dict:
    """Run one command in ``cwd``, stream its output to the Modal log, and keep the tail."""
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "brief_eval"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=8, memory=131072, timeout=90 * 60)
def merge_adapter(adapter: str, out: str) -> dict:
    """Merge a LoRA into the base model with Halo's tool, on the host's memory. The adapter directory carries the
    training chat template, so the merged checkpoint gets the base model's own template back."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  (in the image, not on the launching host)

    result = _run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir", out]
    )
    if result["returncode"] == 0:
        shutil.copy(hf_hub_download(MODEL, "chat_template.jinja"), Path(out) / "chat_template.jinja")
    volume.commit()
    return result


@app.function(timeout=90 * 60, **common)
def smoke_train(n_rows: int = 64, eval_limit: int = 24) -> list[dict]:
    """Tiny LoRA run on generated train-family rows (answer only), then the eval with and without the adapter."""
    sys.path.insert(0, "/workspace")  # the package is importable only inside the container
    from brief.build_sets import TRAIN_SEED_START, build  # noqa: PLC0415
    from brief.tasks import TRAIN_FAMILIES, make_items  # noqa: PLC0415

    fixed = {i["hash"] for items in build().values() for i in items}
    rows = make_items(TRAIN_FAMILIES, TRAIN_SEED_START, per_cell=max(1, n_rows // 24), exclude=fixed)
    Path("/mnt/halo/data").mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/data/smoke_sft.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "content": f"Answer: {r['answer']}"},
                    ]
                }
            )
            + "\n"
            for r in rows
        )
    )

    out_dir = "/mnt/halo/checkpoints/brief-smoke"
    steps = [
        _run(
            [
                "halo",
                "launch",
                "sft",
                "brief/configs/smoke-gemma4-26b-a4b-lora.yaml",
                "-n",
                "1",
                f"--output_dir={out_dir}",
                "--report_to=none",
            ]
        )
    ]
    volume.commit()
    if steps[-1]["returncode"] != 0:
        return steps
    adapters = sorted(Path(out_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    adapter = str(adapters[-1]) if adapters else out_dir
    shared = [
        "--model",
        MODEL,
        "--set",
        "eval_dev",
        "--limit",
        str(eval_limit),
        "--seeds",
        "0",
        "--out",
        "/mnt/halo/brief_eval/smoke",
    ]
    steps.append(_run(["python", "brief/run_eval.py", *shared]))
    steps.append(_run(["python", "brief/run_eval.py", *shared, "--adapter", adapter]))
    volume.commit()
    return steps


@app.function(timeout=90 * 60, **common)
def finetune(completions: list[str], config: str, name: str, selection: str, seeds: list[str]) -> list[dict]:
    """Build the SFT set from sampled completions on the volume, then one Halo SFT run on it. The CPU tests run
    first: they hold the check that a training row renders as the eval's prompt followed by the reply. The set
    is kept on the volume and copied to the path the config trains from, whose copy in the repository it
    replaces for this run."""
    import yaml  # noqa: PLC0415  (in the image, not on the launching host)

    built = f"/mnt/halo/data/{name}_sft.jsonl"
    steps = [_run(["python", "-m", "pytest", "brief/tests", "-q", "-c", "/dev/null", "--rootdir", "/workspace"])]
    if steps[-1]["returncode"] == 0:
        steps.append(
            _run(
                [
                    "python",
                    "brief/build_train.py",
                    "--completions",
                    *(f"/mnt/halo/brief_eval/{d}" for d in completions),
                    "--out",
                    built,
                    "--selection",
                    selection,
                    *(["--seeds", *seeds] if seeds else []),
                ]
            )
        )
    if steps[-1]["returncode"] == 0:
        trained_on = Path("/workspace") / yaml.safe_load(Path("/workspace", config).read_text())["dataset"][0]
        trained_on.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(built, trained_on)
        shutil.copy(f"{built}.stats.json", f"{trained_on}.stats.json")
        steps.append(
            _run(
                [
                    "halo",
                    "launch",
                    "sft",
                    config,
                    "-n",
                    "1",
                    f"--output_dir=/mnt/halo/checkpoints/{name}",
                    "--report_to=none",
                ]
            )
        )
    volume.commit()
    return steps


def _report(steps: list[dict]) -> None:
    for step in steps:
        print("$", " ".join(step["cmd"]), "->", step["returncode"])
        print(step["tail"][-3000:])
    if any(step["returncode"] != 0 for step in steps):
        raise SystemExit(1)


@app.local_entrypoint()
def baseline(
    model: str = MODEL,
    set: str = "eval_dev",
    seeds: str = "0,1,2",
    thinking: str = "on",
    effort: str = "none",
    limit: int = 0,
    batch_size: int = 16,
    max_new_tokens: int = 0,
    adapter: str = "",
    fresh_seed: int = -1,
    per_cell: int = 0,
    levels: str = "",
    families: str = "",
    system_prompt: str = "",
    ids: str = "",
) -> None:
    argv = [
        "--model",
        model,
        "--set",
        set,
        "--seeds",
        *seeds.split(","),
        "--thinking",
        thinking,
        "--effort",
        effort,
        "--batch-size",
        str(batch_size),
    ]
    if effort != "none" and model in EFFORT_TEMPLATES:
        argv += ["--chat-template", EFFORT_TEMPLATES[model]]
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
def regress(
    adapter: str = "", public_items: int = 0, kinds: str = "", system_prompt: str = "", thinking_on_items: int = -1
) -> None:
    argv = ["--model", MODEL, *(["--adapter", adapter] if adapter else [])]
    if public_items:
        argv += ["--public-items", str(public_items)]
    if kinds:
        argv += ["--kinds", *kinds.split(",")]
    if system_prompt:
        argv += ["--system-prompt", system_prompt]
    if thinking_on_items >= 0:
        argv += ["--thinking-on-items", str(thinking_on_items)]
    result = run_regress.remote(argv)
    print(result["tail"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])


@app.local_entrypoint()
def merge(adapter: str, out: str) -> None:
    _report([merge_adapter.remote(adapter, out)])


@app.local_entrypoint()
def served(
    model: str = MODEL,
    set: str = "eval_test",
    seeds: str = "0",
    requests_in_flight: int = 64,
    fresh_seed: int = -1,
    per_cell: int = 0,
    limit: int = 0,
) -> None:
    """``model``: a Hub ID or a full checkpoint on the volume, such as the output of ``merge``."""
    argv = ["--set", set, "--seeds", *seeds.split(","), "--thinking", "off", "--batch-size", str(requests_in_flight)]
    if fresh_seed >= 0:
        argv += ["--fresh-seed", str(fresh_seed)]
    if per_cell:
        argv += ["--per-cell", str(per_cell)]
    if limit:
        argv += ["--limit", str(limit)]
    sandbox = modal.Sandbox.create(
        "bash",
        "-c",
        SERVE_SCRIPT,
        "serve",
        model,
        *argv,
        app=app,
        image=serve_image,
        gpu=GPU,
        volumes={"/mnt/halo": volume},
        timeout=90 * 60,
    )
    for line in sandbox.stdout:
        print(line, end="", flush=True)
    sandbox.wait()
    if sandbox.returncode != 0:
        raise SystemExit(sandbox.returncode)


@app.local_entrypoint()
def smoke() -> None:
    _report(smoke_train.remote())


@app.local_entrypoint()
def train(
    completions: str,
    config: str = "brief/configs/v1-gemma4-26b-a4b-lora.yaml",
    name: str = "brief-v1",
    selection: str = "shortest",
    seeds: str = "",
) -> None:
    """``completions``: comma-separated directory names under brief_eval/ on the volume. The set is built to
    /mnt/halo/data/<name>_sft.jsonl and copied to the path the config's ``dataset`` names. ``seeds``: the
    sampling seeds to build from, every one when empty."""
    _report(finetune.remote(completions.split(","), config, name, selection, seeds.split(",") if seeds else []))
