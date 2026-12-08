"""The runtime-patch ``sitecustomize`` runs the image's own first and names both sets of patches on the identity row."""

import sys

import pytest

from tests.common.repo import REPO_ROOT, load_script_module


def test_the_runtime_hooks_name_the_image_patches_and_their_own(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "docker/vllm/patches"))
    before = list(sys.meta_path)
    try:
        image = load_script_module("docker/vllm/patches/sitecustomize.py")
        runtime = load_script_module("docker/vllm/runtime_patches/sitecustomize.py")
    finally:
        sys.meta_path[:] = before
    served = set(runtime._PATCHES.values())
    assert set(image._PATCHES.values()) <= served
    assert {name for names in runtime._RUNTIME_PATCHES.values() for name in names} <= served
    assert all(isinstance(name, str) for name in served)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
