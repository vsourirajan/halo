"""Memoize the tied-embedding scan per model: every weight-update RPC builds a fresh ``AutoWeightsLoader``, whose tie
scan walks the whole module tree, and the tie structure is fixed once the model is built."""

import logging
import weakref

logger = logging.getLogger(__name__)


def apply() -> None:
    from vllm.model_executor.models import utils  # noqa: PLC0415 — vLLM-only lazy import

    scan = getattr(utils, "_get_tied_embedding_params", None)
    if scan is None:
        logger.warning("Halo tied-embedding scan memo not applied: _get_tied_embedding_params is gone upstream")
        return
    scans = weakref.WeakKeyDictionary()

    def memoized(module):
        if (aliased := scans.get(module)) is None:
            aliased = scans[module] = scan(module)
        return aliased

    utils._get_tied_embedding_params = memoized
    logger.info("Halo tied-embedding scan memo applied")
