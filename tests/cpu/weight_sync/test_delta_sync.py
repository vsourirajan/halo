"""A delta push lands the bits a full push would: the shards' XOR against the last push, sent as its flipped positions,
XORed through the served model's own loader writes (TP slices and fused slots) on first sight and replayed after."""

import types

import pytest
import torch

from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.clients.vllm import DELTA_SYNC_PATCH, VLLMWeightSyncClient
from halo.weight_sync.delta import DELTA_SEPARATOR, build_delta_entry, delta_push
from halo.weight_sync.group import WeightSyncGroup
from halo.weight_sync.pool import WeightSyncPool
from tests.common.repo import REPO_ROOT, load_script_module

_server = load_script_module("docker/vllm/runtime_patches/halo_runtime_delta_sync.py")


def test_the_trainer_names_the_runtime_patch_and_its_separator():
    assert _server._SEPARATOR == DELTA_SEPARATOR
    assert (REPO_ROOT / f"docker/vllm/runtime_patches/{DELTA_SYNC_PATCH}.py").is_file()
    assert f'("{DELTA_SYNC_PATCH}",)' in (REPO_ROOT / "docker/vllm/runtime_patches/sitecustomize.py").read_text()


class _ServedShard(torch.nn.Module):
    """TP rank 1 of 2 of a fused q/k projection and a column-split output, sliced as vLLM's loaders do."""

    def __init__(self):
        super().__init__()
        self.qk = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16), requires_grad=False)
        self.o = torch.nn.Parameter(torch.zeros(4, 2, dtype=torch.bfloat16), requires_grad=False)

    def load_weights(self, weights):
        for name, loaded in weights:
            if name == "o":
                self.o.data.copy_(loaded.narrow(1, 2, 2))
            else:
                self.qk.data.narrow(0, {"q": 0, "k": 2}[name], 2).copy_(loaded.narrow(0, 2, 2))


class _CastingShard(_ServedShard):
    def load_weights(self, weights):
        for _name, loaded in weights:
            self.o.data.copy_(loaded.float().narrow(1, 2, 2).to(torch.bfloat16))


def _flipped(tensor: torch.Tensor, positions: list[int]) -> torch.Tensor:
    bits = tensor.clone().view(torch.int16).view(-1)
    bits[positions] ^= 1
    return bits.view(torch.bfloat16).view(tensor.shape)


def _entries(old: dict, new: dict) -> list:
    masks = {name: (old[name].view(torch.int16) ^ new[name].view(torch.int16)).view(torch.bfloat16) for name in old}
    return [entry for name, mask in masks.items() if (entry := build_delta_entry(name, mask)) is not None]


def _bits_equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    pairs = zip(a.parameters(), b.parameters(), strict=True)
    return all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in pairs)


def test_two_delta_pushes_land_the_bits_a_full_push_does():
    generator = torch.Generator().manual_seed(0)
    v0 = {name: torch.randn(4, 4, generator=generator).to(torch.bfloat16) for name in ("q", "k", "o")}
    v1 = {**v0, "q": _flipped(v0["q"], [9, 13]), "o": _flipped(v0["o"], [3, 15])}
    v2 = {**v1, "k": _flipped(v1["k"], [8]), "o": _flipped(v1["o"], [2])}
    full, served = _ServedShard(), _ServedShard()
    full.load_weights(list(v2.items()))
    served.load_weights(list(v0.items()))
    engine = types.SimpleNamespace(model=served, _halo_delta_writes={})

    _server._apply_entries(engine, _entries(v0, v1))
    assert set(engine._halo_delta_writes) == {"q", "o"}, "an unchanged tensor was sent"
    _server._apply_entries(engine, _entries(v1, v2))

    assert _bits_equal(served, full)


def test_a_loader_that_computes_its_write_is_refused():
    v0 = {"o": torch.ones(4, 4, dtype=torch.bfloat16)}
    engine = types.SimpleNamespace(model=_CastingShard(), _halo_delta_writes={})
    with pytest.raises(NotImplementedError, match="same-dtype copy"):
        _server._apply_entries(engine, _entries(v0, {"o": _flipped(v0["o"], [3])}))


def _pool(reconnects: int = 0) -> WeightSyncPool:
    pool = WeightSyncPool.__new__(WeightSyncPool)
    pool.reconnects = reconnects
    return pool


def test_the_masked_shards_hold_the_xor_and_come_back_as_trained(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA", "1")
    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    pushed = model.weight.detach().clone()
    with delta_push(model, None) as delta:
        assert not delta
    with torch.no_grad():
        model.weight.copy_(_flipped(pushed, [1, 6]))
    trained = model.weight.detach().clone()

    with delta_push(model, None) as delta:
        assert delta
        mask = model.weight.detach().view(torch.int16)
        assert torch.equal(mask, pushed.view(torch.int16) ^ trained.view(torch.int16))
    assert torch.equal(model.weight.detach().view(torch.int16), trained.view(torch.int16))

    with delta_push(model, None):
        assert not model.weight.detach().view(torch.int16).any(), "the base did not advance to the pushed bits"


def test_full_pushes_come_first_on_schedule_and_after_a_reconnect(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA", "1")
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA_FULL_EVERY", "3")
    model = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
    pool = _pool()
    verdicts = []
    for push in range(5):
        if push == 4:
            pool.reconnects = 1
        with delta_push(model, pool) as delta:
            verdicts.append(delta)
    assert verdicts == [False, True, True, False, False]

    with pytest.raises(ValueError, match="vLLM client or server pool"), delta_push(model, object()):
        pass


def test_single_group_reforms_and_failed_full_push_keep_full_sync_pending(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA", "1")
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA_FULL_EVERY", "0")
    model = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
    group = WeightSyncGroup.__new__(WeightSyncGroup)
    group.reforms = 0
    pool = WeightSyncPool.__new__(WeightSyncPool)
    pool._topology = "single_group"
    pool._reconnects = 0
    pool._restarted_urls = set()
    pool._clients = [group]

    with delta_push(model, pool) as delta:
        assert not delta
    with delta_push(model, pool) as delta:
        assert delta

    # Marking a server restarted under single_group forces a full push; if that push raises, the next push stays full.
    pool.mark_servers_restarted(["http://server0:8000"])
    with pytest.raises(RuntimeError, match="boom"), delta_push(model, pool) as delta:
        assert not delta
        raise RuntimeError("boom")
    with delta_push(model, pool) as delta:
        assert not delta

    # A silent group re-form also advances pool.reconnects and forces the next push full.
    group.reforms += 1
    with delta_push(model, pool) as delta:
        assert not delta
    with delta_push(model, pool) as delta:
        assert delta


def test_failed_finish_weight_update_keeps_prior_delta_base_for_vllm_client(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA", "1")
    monkeypatch.setenv("HALO_WEIGHT_SYNC_DELTA_FULL_EVERY", "0")

    class _StubVLLMClient(VLLMWeightSyncClient):
        def __init__(self):
            self.sent: list[tuple[str, torch.Tensor]] = []
            self.fail_finish = False
            self.aborts = 0

        def scope_co_load_groups(self, module_names):
            pass

        def update_named_param(self, name, weights, *, owned=False):
            self.sent.append((name, weights.detach().clone()))

        def finish_weight_update(self):
            if self.fail_finish:
                raise RuntimeError("finish failed")

        def abort_weight_update(self):
            self.aborts += 1

    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    client = _StubVLLMClient()
    v0 = model.weight.detach().clone()

    # Push 1 goes full and commits v0.
    sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
    assert len(client.sent) == 1 and DELTA_SEPARATOR not in client.sent[0][0]

    # Flip weights, then fail finish_weight_update: live shards must restore, and base must stay at v0.
    with torch.no_grad():
        model.weight.copy_(_flipped(v0, [1, 6]))
    v1 = model.weight.detach().clone()
    client.sent.clear()
    client.fail_finish = True
    with pytest.raises(RuntimeError, match="finish failed"):
        sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
    assert client.aborts == 1
    assert torch.equal(model.weight.detach().view(torch.int16), v1.view(torch.int16))

    # Retry succeeds and must still emit the delta against v0 rather than treating v1 as already committed.
    client.sent.clear()
    client.fail_finish = False
    sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
    assert len(client.sent) == 1 and DELTA_SEPARATOR in client.sent[0][0]

    # Once committed, pushing unchanged v1 emits no delta entries.
    client.sent.clear()
    sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
    assert client.sent == []


def test_a_loader_that_assigns_into_a_parameter_is_refused():
    class _AssigningShard(_ServedShard):
        def load_weights(self, weights):
            for _name, loaded in weights:
                self.o.data[:] = loaded.narrow(1, 2, 2)

    v0 = {"o": torch.ones(4, 4, dtype=torch.bfloat16)}
    engine = types.SimpleNamespace(model=_AssigningShard(), _halo_delta_writes={})
    with pytest.raises(NotImplementedError, match="same-dtype copy"):
        _server._apply_entries(engine, _entries(v0, {"o": _flipped(v0["o"], [3])}))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
