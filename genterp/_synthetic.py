"""Synthetic singleton-bag batches for demos and tests."""

from __future__ import annotations

import torch


def make_batch(B: int = 2, M: int = 4, T: int = 12, n_atoms: int = 128, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)

    def draw(n: int) -> list[int]:
        return [int(torch.randint(1, n_atoms, (1,), generator=g).item()) for _ in range(n)]

    s_atoms, e_atoms = zip(*[(draw(M), draw(T)) for _ in range(B)], strict=True)
    ages = torch.linspace(20 * 365.25, 70 * 365.25, T).unsqueeze(0).expand(B, T).contiguous()
    event_atoms = torch.tensor(e_atoms, dtype=torch.long)
    censor_age = ages[:, -1] + 30.0
    event_values = torch.full((B, T), float("nan"), dtype=torch.float32)
    has_val = torch.rand(B, T, generator=g) < 0.4
    event_values[has_val] = torch.randn(B, T, generator=g)[has_val] * 1.5
    return {
        "static_atoms": torch.tensor(s_atoms, dtype=torch.long),
        "static_pad": torch.zeros(B, M, dtype=torch.bool),
        "event_atoms": event_atoms,
        "event_pad": torch.zeros(B, T, dtype=torch.bool),
        "event_ages": ages,
        "event_values": event_values,
        "target_atoms": event_atoms.clone(),
        "censor_age": censor_age,
        "sex": torch.tensor([i % 2 for i in range(B)], dtype=torch.long),
    }
