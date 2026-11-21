"""Learned optimization for hydroflow-opt.

``proposal`` contains the guided per-individual design-proposal
implementation (SAC/TD3 + pygmo UDA). The island-level meta-controller
is added in the next step under ``env``, ``controller`` and ``islands``.
"""
from __future__ import annotations

from typing import Any

__all__ = ["RLProposalUDA", "RLSpec"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from hydroflow_opt.rl import proposal
        return getattr(proposal, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
