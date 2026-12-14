"""Prints a sweep's table (samples per second per GPU and seconds per sync, base vs head, per point), the geometric mean
speedup and the points block of competition/submission.yaml. Usage: summarize.py <sweep dir>"""

import json
import math
import re
import sys
from pathlib import Path

RESULT = re.compile(r"RESULT (\{.*\})")


def read(path: Path) -> dict | None:
    match = path.is_file() and RESULT.search(path.read_text())
    return json.loads(match.group(1)) if match else None


def main(sweep: Path) -> None:
    points = sorted(
        (p for p in sweep.iterdir() if p.is_dir() and re.fullmatch(r"gen\d+-r\d+", p.name)),
        key=lambda p: tuple(int(n) for n in re.findall(r"\d+", p.name)),
    )
    print("| point | base samples/s/GPU | head samples/s/GPU | speedup | base sync s | head sync s |")
    print("|---|---|---|---|---|---|")
    speedups, block = [], []
    for point in points:
        base, head = read(point / "base.metrics.txt"), read(point / "head.metrics.txt")
        tokens, rollouts = re.findall(r"\d+", point.name)
        label = f"{tokens} generated tokens, {rollouts} rollouts per step"
        if base is None or head is None:
            print(
                f"| {point.name} | {base and base['samples_per_second_per_gpu']} | "
                f"{head and head['samples_per_second_per_gpu']} | failed | | |"
            )
            continue
        b, h = base["samples_per_second_per_gpu"], head["samples_per_second_per_gpu"]
        speedups.append(h / b)
        print(
            f"| {point.name} | {b:.4f} | {h:.4f} | {h / b:.2f}x | {base['seconds_per_sync']:.3f} | "
            f"{head['seconds_per_sync']:.3f} |"
        )
        block.append(f'    - {{label: "{label}", baseline: {b:.4f}, value: {h:.4f}}}')
    if speedups:
        print(
            f"\ngeometric mean speedup over {len(speedups)} points: "
            f"{math.exp(sum(map(math.log, speedups)) / len(speedups)):.3f}x\n\n  points:"
        )
        print("\n".join(block))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
