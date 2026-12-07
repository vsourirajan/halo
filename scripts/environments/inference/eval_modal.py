#!/usr/bin/env python
"""Run the 3-seed Gemma 4 drug-discovery & Litmus evaluation on Modal using Halo's prebuilt vLLM image.

Starts a local vLLM server inside a single Modal GPU container with Gemma 4's exact serving flags
(``--moe-backend triton --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
--return-tokens-as-token-ids``), runs ``eval_drug_discovery.py`` against ``http://127.0.0.1:8000/v1``
with Gemma 4's model-card sampling settings (``temperature=1.0, top_p=0.95, top_k=64``) across 3 seeds,
and saves the JSON summary to a Modal Volume.

Usage:
    modal run scripts/environments/inference/eval_modal.py \\
        --model google/gemma-4-26B-A4B-it \\
        --dataset-path ../data/unified/eval_primary.jsonl \\
        --budget 0 --out-name base_eval_primary_b0.json
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "halo-gemma4-drug-discovery-eval"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"

REPO_ROOT = Path(__file__).resolve().parents[3]

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .add_local_dir(str(REPO_ROOT / "docker/vllm/runtime_patches"), remote_path="/opt/halo_runtime_patches")
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "jinja-templates"), remote_path="/jinja-templates")
    .env(
        {
            "PYTHONPATH": "/opt/halo_runtime_patches:/workspace",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/mnt/halo-eval/hf",
            "HF_DATASETS_CACHE": "/mnt/halo-eval/hf/datasets",
        }
    )
)

volume = modal.Volume.from_name("halo-eval-results", create_if_missing=True, version=2)
app = modal.App(APP_NAME)


def _wait_for_vllm(port: int = 8000, timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(3)
    raise TimeoutError(f"vLLM did not become healthy on port {port} within {timeout_s}s")


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/mnt/halo-eval": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_eval_remote(
    model: str,
    dataset_jsonl_text: str | None,
    hf_dataset: str | None,
    hf_split: str,
    env_mode: str,
    budget: int,
    seeds: list[int],
    max_workers: int,
    out_name: str,
    tp_size: int = 2,
) -> dict:
    out_dir = Path("/mnt/halo-eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo-eval/hf/datasets").mkdir(parents=True, exist_ok=True)

    if dataset_jsonl_text is not None:
        dataset_arg = "/tmp/eval_dataset.jsonl"
        Path(dataset_arg).write_text(dataset_jsonl_text, encoding="utf-8")
    elif hf_dataset:
        dataset_arg = hf_dataset
    else:
        raise ValueError("Provide either dataset_jsonl_text or hf_dataset")

    vllm_cmd = [
        "vllm",
        "serve",
        model,
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(tp_size),
        "--gpu-memory-utilization",
        "0.88",
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
    ]
    vllm_proc = subprocess.Popen(vllm_cmd)
    try:
        _wait_for_vllm(port=8000, timeout_s=600)
        out_path = out_dir / out_name
        eval_cmd = [
            "python3",
            "/workspace/scripts/environments/inference/eval_drug_discovery.py",
            "--model",
            model,
            "--base_url",
            "http://127.0.0.1:8000/v1",
            "--dataset",
            dataset_arg,
            "--split",
            hf_split,
            "--env_mode",
            env_mode,
            "--budget",
            str(budget),
            "--temperature",
            "1.0",
            "--top_p",
            "0.95",
            "--top_k",
            "64",
            "--max_tokens",
            "4096",
            "--max_workers",
            str(max_workers),
            "--output_path",
            str(out_path),
            "--seeds",
            *(str(s) for s in seeds),
        ]
        subprocess.run(eval_cmd, check=True)
        volume.commit()
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


@app.local_entrypoint()
def main(
    model: str = "google/gemma-4-26B-A4B-it",
    dataset_path: str = "",
    hf_dataset: str = "",
    hf_split: str = "test",
    env_mode: str = "organization",
    budget: int = 0,
    seeds: str = "42,43,44",
    max_workers: int = 32,
    out_name: str = "eval_result.json",
) -> None:
    jsonl_text = Path(dataset_path).read_text(encoding="utf-8") if dataset_path else None
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    report = run_eval_remote.remote(
        model=model,
        dataset_jsonl_text=jsonl_text,
        hf_dataset=hf_dataset or None,
        hf_split=hf_split,
        env_mode=env_mode,
        budget=budget,
        seeds=seed_list,
        max_workers=max_workers,
        out_name=out_name,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "per_seed"}, indent=2))
