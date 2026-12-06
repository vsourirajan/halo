"""The RL weight sync's coalesced dense gather rebuilds every ``Shard(0)`` parameter bit for bit as ``full_tensor()``
does, on four gloo ranks: rows a rank holds none of, a 1-D parameter and mixed dtypes included."""

import datetime
import os

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from halo.trainers.grpo.rollout.weight_push import _gather_shard0
from tests.common.gloo import run_gloo_ranks

WORLD = 4
PG_TIMEOUT = datetime.timedelta(seconds=120)
SHAPES = (
    ((10, 3), torch.bfloat16),
    ((5, 4), torch.float32),
    ((1, 7), torch.bfloat16),
    ((3,), torch.float32),
    ((8, 2, 2), torch.int64),
)


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    generator = torch.Generator().manual_seed(0)
    full = [
        torch.randn(shape, generator=generator).to(dtype)
        if dtype.is_floating_point
        else torch.randint(0, 100, shape, generator=generator)
        for shape, dtype in SHAPES
    ]
    group = [(f"p{index}", distribute_tensor(tensor, mesh, [Shard(0)])) for index, tensor in enumerate(full)]
    gathered = _gather_shard0(group, keep=True)
    dropped = _gather_shard0(group, keep=False)
    reference = [data.full_tensor() for _, data in group]
    torch.save(
        {"gathered": gathered, "dropped": dropped, "reference": reference}, os.path.join(out, f"rank{rank}.pt")
    )


def test_the_coalesced_gather_rebuilds_each_parameter_as_full_tensor_does(tmp_path):
    run_gloo_ranks(_worker, WORLD, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(WORLD):
        result = torch.load(tmp_path / f"rank{rank}.pt")
        assert [name for name, _ in result["gathered"]] == [f"p{index}" for index in range(len(SHAPES))]
        for (_, got), want in zip(result["gathered"], result["reference"], strict=True):
            assert got.dtype == want.dtype and got.shape == want.shape and torch.equal(got, want)
        assert result["dropped"] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
