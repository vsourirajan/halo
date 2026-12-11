"""The runtime-patch ``sitecustomize`` keeps the image's patches on the identity row, and the split log-prob kernels
match a full log-softmax under Triton's interpreter, rows a sampling filter masked chunk by chunk included."""

import sys

import pytest

from tests.common.repo import REPO_ROOT, load_script_module, probe_findings

_MARKER = "SPLIT_LOGPROBS_MISMATCHES:"
_PROBE = (
    f"MARKER = {_MARKER!r}\n"
    + """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.common.repo import load_script_module
split = load_script_module("docker/vllm/runtime_patches/halo_runtime_split_logprobs.py")
torch.manual_seed(0)
logits = torch.randn(3, 5000) * 4
logits[1, :4096] = float("-inf")
sampled = torch.tensor([7, 4500, 4999])
ids = torch.stack([sampled, torch.tensor([1, 4097, 0])], dim=1)
logprobs, ranks = split.split_token_logprobs(logits, ids, sampled, 1024)
reference = torch.log_softmax(logits, dim=-1).gather(1, ids)
reference_ranks = (logits >= logits.gather(1, sampled[:, None])).sum(dim=1)
findings = []
if not torch.allclose(logprobs, reference, atol=1e-5):
    findings.append(f"logprobs {logprobs.tolist()} != {reference.tolist()}")
if not torch.equal(ranks, reference_ranks):
    findings.append(f"ranks {ranks.tolist()} != {reference_ranks.tolist()}")
print(MARKER + "|".join(findings))
"""
)


def test_the_runtime_hooks_keep_the_image_patches_on_the_identity_row(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "docker/vllm/patches"))
    before = list(sys.meta_path)
    try:
        image = load_script_module("docker/vllm/patches/sitecustomize.py")
        runtime = load_script_module("docker/vllm/runtime_patches/sitecustomize.py")
    finally:
        sys.meta_path[:] = before
    assert all(isinstance(value, str) for value in runtime._PATCHES.values())
    # The identity row joins the values with commas and the client splits it back into patch names.
    served = {name for value in runtime._PATCHES.values() for name in value.split(",")}
    assert set(image._PATCHES.values()) <= served
    assert {name for names in runtime._RUNTIME_PATCHES.values() for name in names} <= served


def test_the_split_log_probs_match_a_full_log_softmax():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
