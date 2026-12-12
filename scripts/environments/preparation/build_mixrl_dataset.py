#!/usr/bin/env python
"""Builds the MixRL submission dataset for the Hub: config "default" holds the training rows ("train") and the held-out
rows the trainer evaluates on ("validation"); config "test" holds the full-suite test rows ("test") that
competition/eval.sh scores. Every row is routed by its `environment` column (litmus, drug_discovery, anchor) and graded
by its `grading_mode`. A test prompt stored as a one-message JSON list becomes plain text and test takes train's column
types. `train` keeps the mix's repeated rows; refuses an id shared between splits or repeated within
validation or test, a test prompt in another split, and any row naming an absolute machine path.

    python scripts/environments/preparation/build_mixrl_dataset.py --train_dataset <save_to_disk dir with train and a
        held-out split> --test_jsonl <test rows> --output_dir <dir> [--repo_id <org/name>]
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, load_from_disk

MACHINE_PATH = re.compile(r"(?<![\w.:])/(?:workspace|scratch|home|model|fsx\w*|opt|tmp)/")
HELD_OUT_SPLITS = ("test", "validation")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train_dataset", required=True, help="save_to_disk dir holding 'train' and a held-out split.")
    p.add_argument("--test_jsonl", required=True, help="The full-suite test rows, one JSON object per line.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--repo_id", default="<org>/<name>", help="Hub id the data card's examples name.")
    return p.parse_args(argv)


def plain_prompt(prompt: str) -> str:
    """A prompt stored as a JSON list holding one user message becomes that message's text, as in the other splits."""
    if not prompt.lstrip().startswith("["):
        return prompt
    messages = json.loads(prompt)
    if len(messages) != 1 or messages[0].get("role") != "user" or set(messages[0]) != {"role", "content"}:
        raise SystemExit(f"prompt is a message list other than one user turn: {prompt[:120]!r}")
    return messages[0]["content"]


def load_splits(train_dataset: str, test_jsonl: str) -> dict[str, Dataset]:
    source = load_from_disk(train_dataset)
    if not isinstance(source, DatasetDict) or "train" not in source:
        raise SystemExit(f"{train_dataset} must be a DatasetDict with a 'train' split")
    held_out = next((s for s in HELD_OUT_SPLITS if s in source), None)
    if held_out is None:
        raise SystemExit(f"{train_dataset} has no held-out split ({' or '.join(HELD_OUT_SPLITS)})")
    with open(test_jsonl) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    test = Dataset.from_list([{**r, "prompt": plain_prompt(r["prompt"])} for r in rows])
    shared = {k: v for k, v in source["train"].features.items() if k in test.features}
    test = test.cast(Features({**test.features, **shared}))
    return {"train": source["train"], "validation": source[held_out], "test": test}


def check(splits: dict[str, Dataset]) -> None:
    for name in ("validation", "test"):
        repeated = [i for i, n in Counter(splits[name]["id"]).items() if n > 1]
        if repeated:
            raise SystemExit(f"{len(repeated)} ids repeat within {name}, e.g. {repeated[:3]}")
    names = list(splits)
    for a_i, a in enumerate(names):
        for b in names[a_i + 1 :]:
            shared = set(splits[a]["id"]) & set(splits[b]["id"])
            if shared:
                raise SystemExit(f"{len(shared)} ids appear in both {a} and {b}, e.g. {sorted(shared)[:3]}")
    test_prompts = {p.strip() for p in splits["test"]["prompt"]}
    for name in ("train", "validation"):
        shared = sum(p.strip() in test_prompts for p in splits[name]["prompt"])
        if shared:
            raise SystemExit(f"{shared} {name} prompts also appear in test")
    for name, ds in splits.items():
        for row in ds:
            hit = MACHINE_PATH.search(json.dumps(row))
            if hit:
                raise SystemExit(f"{name} row {row['id']} names a machine path ({hit.group(0)})")


def subcategory(row: dict) -> str | None:
    if row["environment"] == "litmus":
        return f"property type: {row['property_type']}" if row.get("property_type") else None
    return (row.get("eval_group") or row["task_family"]).split("/")[-1]


def counts(ds: Dataset) -> list[str]:
    by_env: dict[str, Counter[str]] = {}
    families: dict[str, set[str]] = {}
    for row in ds:
        by_env.setdefault(row["environment"], Counter())[subcategory(row)] += 1
        families.setdefault(row["environment"], set()).add(row["task_family"])
    lines = []
    for env, subs in sorted(by_env.items()):
        total = sum(subs.values())
        if None in subs:
            lines.append(f"- {env}: {total} ({len(families[env])} task families)")
            continue
        lines.append(f"- {env}: {total}")
        lines += [f"  - {sub}: {n}" for sub, n in sorted(subs.items())]
    return lines


SOURCES = [
    "## Sources",
    "",
    "- **Litmus** (`environment: litmus`). The 482 `test` rows are the official test split of NVIDIA's Litmus bench, from",
    "  the Nemotron 3 Ultra training blends:",
    "  [nvidia/Nemotron-RL-litmus-bench-v0.1](https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.1).",
    "  The `train` and `validation` Litmus rows (`source: litmus_v0.2`) are sampled from",
    "  [nvidia/Nemotron-RL-litmus-bench-v0.2](https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.2).",
    "  All Litmus rows are graded with the NeMo Gym `litmus_agent` grader.",
    "- **Anchors** (`environment: anchor`, `source: nemotron3_ultra_rlvr`). Verifiable general-reasoning rows sampled",
    "  from the RLVR stage of the Nemotron 3 Ultra training blends,",
    "  [nvidia/Nemotron-RL-Ultra-Training-Blends](https://huggingface.co/datasets/nvidia/Nemotron-RL-Ultra-Training-Blends)",
    "  (`rlvr1.jsonl`, revision `79f8eda15ea12e1adf7bb14dcb338a29d391b80e`), each keeping its original verifier:",
    "  - `anchor_mcqa_*`: multiple-choice STEM questions from",
    "    [nvidia/Nemotron-RL-knowledge-mcqa](https://huggingface.co/datasets/nvidia/Nemotron-RL-knowledge-mcqa), graded",
    "    by answer match.",
    "  - `anchor_math`: the blend's math rows, whose questions come from",
    "    [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) and",
    "    [Skywork/Skywork-OR1-RL-Data](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data), graded by answer",
    "    match.",
    "  - `anchor_instruction_following`: from",
    "    [nvidia/Nemotron-RL-instruction_following](https://huggingface.co/datasets/nvidia/Nemotron-RL-instruction_following),",
    "    graded by its instruction checkers.",
    "  - `anchor_json_schema`: from",
    "    [nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2](https://huggingface.co/datasets/nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2),",
    "    graded by JSON-schema validation.",
    "- **Drug discovery** (`environment: drug_discovery`, `source: drug_discovery_v3`). Five task families",
    "  (lead optimization, pharmacophore SAR induction, pocket pharmacophore 3D, protein epistasis design, SMILES ADMET",
    "  efficiency) inspired by [DrugDiscoveryBench](https://labs.scale.com/leaderboard/drugdiscoverybench) and",
    "  [smdd-bench](https://arxiv.org/abs/2605.21740). Tasks were synthetically generated with `gpt-oss-120b` on Nebius",
    "  Token Factory from deterministic oracle specifications, so every answer is computed by the oracle rather than",
    "  the model, then filtered by difficulty (base-model pass rate) and diversity.",
]


def data_card(splits: dict[str, Dataset], repo_id: str) -> str:
    header = "\n".join(
        [
            "---",
            "configs:",
            "- config_name: default",
            "  data_files:",
            "  - split: train",
            "    path: default/train.parquet",
            "  - split: validation",
            "    path: default/validation.parquet",
            "- config_name: test",
            "  data_files:",
            "  - split: test",
            "    path: test/test.parquet",
            "---",
        ]
    )
    body = [
        "",
        "# MixRL: Litmus, drug discovery and anchors",
        "",
        "Built for the **White Circle Halo Competition** (post-training track): the RL training mix, the held-out rows",
        "evaluated during training, and the test set our submission's eval command scores.",
        "",
        "Each row is routed by its `environment` column (`litmus`: closed-book chemistry questions; `drug_discovery`:",
        "multi-turn tasks with workbench tools; `anchor`: tool-less general tasks) and graded by its `grading_mode`.",
        "",
        "| config | split | rows | use |",
        "|---|---|---|---|",
        f"| default | train | {len(splits['train'])} | RL training rows |",
        f"| default | validation | {len(splits['validation'])} | held-out rows evaluated during training |",
        f"| test | test | {len(splits['test'])} | the reported evaluation (competition/eval.sh) |",
        "",
        "No id or prompt in `test` appears in `train` or `validation`, and no id is shared between any two splits.",
        f"`train` holds {len(set(splits['train']['id']))} distinct rows; the rest repeat rows of under-represented",
        "families so the mix meets its per-domain shares, exactly as it was trained.",
        "",
        "```python",
        "from datasets import load_dataset",
        f'train = load_dataset("{repo_id}", split="train")',
        f'test = load_dataset("{repo_id}", "test", split="test")',
        "```",
    ]
    for name, ds in splits.items():
        body += ["", f"## {name}", "", *counts(ds)]
    body += ["", *SOURCES]
    return header + "\n" + "\n".join(body) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    splits = load_splits(args.train_dataset, args.test_jsonl)
    check(splits)
    out = Path(args.output_dir)
    for config, name in (("default", "train"), ("default", "validation"), ("test", "test")):
        (out / config).mkdir(parents=True, exist_ok=True)
        splits[name].to_parquet(str(out / config / f"{name}.parquet"))
    (out / "README.md").write_text(data_card(splits, args.repo_id))
    print({name: len(ds) for name, ds in splits.items()})


if __name__ == "__main__":
    main()
