"""The sweep's model and prompts: Gemma 4 26B-A4B at a pinned revision in a local directory, and DAPO-Math-17k's
English split as a jsonl of prompt and integer answer. Each is fetched once. Usage: prepare.py <model dir> <jsonl>
(DATASET_SOURCE names a local copy of the dataset repo instead of the Hub)."""

import json
import os
import sys
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATASET_ID = "open-r1/DAPO-Math-17k-Processed"


def main(model_dir: Path, jsonl: Path) -> None:
    if not (model_dir / "config.json").is_file():
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=model_dir)
    if not jsonl.is_file():
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        rows = load_dataset(os.environ.get("DATASET_SOURCE", DATASET_ID), "en", split="train")
        partial = jsonl.with_suffix(".partial")
        with partial.open("w") as f:
            for row in rows:
                f.write(json.dumps({"prompt": row["prompt"], "solution": row["solution"]}) + "\n")
        partial.rename(jsonl)
    print(f"[prepare] model {model_dir}, prompts {jsonl}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
