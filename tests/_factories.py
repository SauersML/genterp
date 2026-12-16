"""Tiny synthetic batches and configs for tests."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import torch

from genterp import GenterpConfig
from genterp._synthetic import make_batch as make_batch


def tiny_config(n_atoms: int = 128, dim: int = 64, n_heads: int = 4, n_layers: int = 2) -> GenterpConfig:
    return GenterpConfig(
        n_atoms=n_atoms,
        dim=dim,
        n_heads=n_heads,
        n_layers=n_layers,
        n_static_blocks=1,
        k_static_summary=4,
        n_time_mix=4,
        time_phi_dim=16,
    )


CPU = SimpleNamespace(device=torch.device("cpu"), autocast=contextlib.nullcontext)  # stands in for a TorchRuntime
