#!/usr/bin/env python
"""Unit tests for the runtime vLLM ``return_flat_top_logprobs`` patch (no Docker rebuild required)."""

import asyncio
import sys
import types
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel

from halo.environments.episodes.candidate_logprobs import NO_CANDIDATE_ID, parse_vllm_candidates

_PATCH_DIR = "docker/vllm/runtime_patches"
_PROTOCOL_MOD = "vllm.entrypoints.openai.chat_completion.protocol"
_SERVING_MOD = "vllm.entrypoints.openai.chat_completion.serving"


@dataclass
class _FakeLogprobEntry:
    logprob: float
    rank: int | None


@dataclass
class _FakeFlatLogprobs:
    start_indices: list[int]
    end_indices: list[int]
    token_ids: list[int]
    logprobs: list[float]

    def __len__(self) -> int:
        return len(self.start_indices)


class _FakeSamplingParams:
    def __init__(self) -> None:
        self.flat_logprobs = False


def _import_patch_module():
    from pathlib import Path

    patch_dir = str(Path(__file__).resolve().parents[3] / _PATCH_DIR)
    if patch_dir not in sys.path:
        sys.path.insert(0, patch_dir)
    import halo_runtime_flat_top_logprobs  # type: ignore[import-not-found]

    return halo_runtime_flat_top_logprobs


def test_runtime_patch_roundtrips_pydantic_and_candidate_logprobs():
    patch_mod = _import_patch_module()

    class ChatCompletionRequest(BaseModel):
        model: str = "gemma-4"
        logprobs: bool = False
        top_logprobs: int | None = None

        def to_sampling_params(self):
            return _FakeSamplingParams()

    class ChatCompletionResponseChoice(BaseModel):
        index: int = 0
        routed_experts: str | None = None

    class ChatCompletionResponse(BaseModel):
        choices: list[ChatCompletionResponseChoice]

    seen_num_output_top_logprobs: list[int | None] = []

    class OpenAIServingChat:
        def _create_chat_logprobs(self, token_ids, top_logprobs, num_output_top_logprobs=None):
            seen_num_output_top_logprobs.append(num_output_top_logprobs)
            return {"sampled_only": num_output_top_logprobs == 0}

        async def chat_completion_full_generator(self, request, raw_logprobs):
            self._create_chat_logprobs(
                token_ids=[10, 20],
                top_logprobs=raw_logprobs,
                num_output_top_logprobs=request.top_logprobs,
            )
            return ChatCompletionResponse(choices=[ChatCompletionResponseChoice(index=0)])

    proto_mod = types.ModuleType(_PROTOCOL_MOD)
    proto_mod.ChatCompletionRequest = ChatCompletionRequest
    proto_mod.ChatCompletionResponseChoice = ChatCompletionResponseChoice
    proto_mod.ChatCompletionResponse = ChatCompletionResponse

    serv_mod = types.ModuleType(_SERVING_MOD)
    serv_mod.OpenAIServingChat = OpenAIServingChat

    saved = {k: sys.modules.get(k) for k in (_PROTOCOL_MOD, _SERVING_MOD)}
    sys.modules[_PROTOCOL_MOD] = proto_mod
    sys.modules[_SERVING_MOD] = serv_mod
    try:
        patch_mod.apply()
        # Idempotent second call must be a clean no-op.
        patch_mod.apply()

        # 1. Default request has return_flat_top_logprobs=False and preserves num_output_top_logprobs.
        req_default = ChatCompletionRequest(logprobs=True, top_logprobs=2)
        assert req_default.return_flat_top_logprobs is False
        assert req_default.to_sampling_params().flat_logprobs is False

        server = OpenAIServingChat()
        dict_logprobs = [
            {10: _FakeLogprobEntry(-0.2, 1), 11: _FakeLogprobEntry(-1.5, 2), 99: _FakeLogprobEntry(-5.0, 5)},
            {20: _FakeLogprobEntry(-0.1, 1), 21: _FakeLogprobEntry(-2.0, 2)},
        ]
        resp_default = asyncio.run(server.chat_completion_full_generator(req_default, dict_logprobs))
        assert seen_num_output_top_logprobs[-1] == 2
        assert resp_default.choices[0].flat_top_logprobs is None

        # 2. Dict-per-position logprobs with return_flat_top_logprobs=True.
        req_flat = ChatCompletionRequest(logprobs=True, top_logprobs=3, return_flat_top_logprobs=True)
        assert req_flat.to_sampling_params().flat_logprobs is True
        resp_flat = asyncio.run(server.chat_completion_full_generator(req_flat, dict_logprobs))
        assert seen_num_output_top_logprobs[-1] == 0

        dumped = resp_flat.model_dump()
        flat_payload = dumped["choices"][0]["flat_top_logprobs"]
        assert flat_payload is not None
        assert flat_payload["shape"] == [2, 3]

        parsed = parse_vllm_candidates(flat_payload, tokens=2, k=3)
        assert parsed is not None
        assert parsed.ids.tolist() == [[10, 11, NO_CANDIDATE_ID], [20, 21, NO_CANDIDATE_ID]]
        assert np.allclose(parsed.logps[0, :2], [-0.2, -1.5], atol=1e-5)
        assert np.isneginf(parsed.logps[0, 2])

        # 3. FlatLogprobs-shaped input (slot 0 = sampled token, slots 1..k = top-k candidates).
        flat_input = _FakeFlatLogprobs(
            start_indices=[0, 4],
            end_indices=[4, 7],
            token_ids=[100, 101, 102, 103, 200, 201, 202],
            logprobs=[-0.5, -0.1, -0.8, -1.2, -0.3, -0.2, -0.9],
        )
        resp_native = asyncio.run(server.chat_completion_full_generator(req_flat, flat_input))
        parsed_native = parse_vllm_candidates(resp_native.model_dump()["choices"][0]["flat_top_logprobs"], tokens=2, k=3)
        assert parsed_native is not None
        assert parsed_native.ids.tolist() == [[101, 102, 103], [201, 202, NO_CANDIDATE_ID]]
        assert np.allclose(parsed_native.logps[1, :2], [-0.2, -0.9], atol=1e-5)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_runtime_sitecustomize_preserves_stock_vllm_image_identity_patch():
    """Stock ``vllm_image_identity_patch.py`` runs ``','.join(sorted(sys.modules['sitecustomize']._PATCHES.values()))``;
    every value in runtime ``sitecustomize._PATCHES`` must stay a plain ``str`` so ``/server_info`` reports identity."""
    import importlib.util
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    rt_path = repo_root / "docker/vllm/runtime_patches/sitecustomize.py"
    id_path = repo_root / "docker/vllm/patches/vllm_image_identity_patch.py"

    saved_meta = list(sys.meta_path)
    saved_mods = {k: sys.modules.get(k) for k in ("sitecustomize", "vllm", "vllm.envs")}
    try:
        spec = importlib.util.spec_from_file_location("_test_rt_sitecustomize", rt_path)
        assert spec is not None and spec.loader is not None
        rt_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt_mod)

        assert all(isinstance(v, str) for v in rt_mod._PATCHES.values())
        assert "halo_runtime_flat_top_logprobs" in rt_mod._PATCHES[_PROTOCOL_MOD]
        assert "halo_runtime_sampler_replay" in rt_mod._PATCHES[_PROTOCOL_MOD]

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.__version__ = "0.32.0"
        envs_mod = types.ModuleType("vllm.envs")
        envs_mod.environment_variables = {}
        vllm_mod.envs = envs_mod

        sys.modules["sitecustomize"] = rt_mod
        sys.modules["vllm"] = vllm_mod
        sys.modules["vllm.envs"] = envs_mod

        id_spec = importlib.util.spec_from_file_location("_test_vllm_identity", id_path)
        assert id_spec is not None and id_spec.loader is not None
        id_mod = importlib.util.module_from_spec(id_spec)
        id_spec.loader.exec_module(id_mod)
        id_mod.apply()

        identity = envs_mod.environment_variables["VLLM_HALO_PATCHES"]()
        assert identity.startswith("0.32.0|")
        assert "halo_runtime_flat_top_logprobs" in identity
        assert "halo_runtime_sampler_replay" in identity
    finally:
        sys.meta_path[:] = saved_meta
        for k, prev in saved_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
