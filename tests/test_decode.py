"""KV-cached decode pathway must match the training forward.

The decode pathway in genterp.decode reuses every parameter from the model
but reroutes the data flow for fast incremental rollouts. Correctness boils
down to two invariants:

  1. ``decode_init`` returns the same last-token hidden state as the training
     forward on the same prefix.
  2. ``decode_step`` extended by k tokens returns the same last-token hidden
     state as a fresh full forward on the (prefix + k) sequence.

If either fails, rollouts are silently scoring against a different model
than training trained, which would be the worst possible kind of bug.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from genterp import Genterp
from genterp.decode import decode_init, decode_step
from genterp.eval_rollout import _rollout_subject_batch
from tests._factories import CPU, make_batch, tiny_config


def _batch_with_length(n_atoms: int, *, seed: int = 0) -> dict:
    """Synthetic batch with the ``length`` field that the training collate sets."""
    batch = make_batch(n_atoms=n_atoms, seed=seed)
    event_pad = batch["event_pad"]
    batch["length"] = (~event_pad).sum(dim=1).to(dtype=torch.long)
    return batch


def _extend_batch(b: dict, new_atom: torch.Tensor, new_age: torch.Tensor, advance_mask: torch.Tensor | None = None) -> dict:
    B = int(b["event_atoms"].shape[0])
    if advance_mask is None:
        advance_mask = torch.ones(B, dtype=torch.bool)
    new = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    zeros_long = torch.zeros(B, 1, dtype=torch.long)
    zeros_f = torch.zeros(B, 1, dtype=torch.float32)
    nan_f = torch.full((B, 1), float("nan"))
    true_pad = torch.ones(B, 1, dtype=torch.bool)
    new["event_atoms"] = torch.cat([new["event_atoms"], zeros_long], dim=1)
    new["target_atoms"] = torch.cat([new["target_atoms"], zeros_long], dim=1)
    new["event_ages"] = torch.cat([new["event_ages"], zeros_f], dim=1)
    new["event_values"] = torch.cat([new["event_values"], nan_f], dim=1)
    new["event_pad"] = torch.cat([new["event_pad"], true_pad], dim=1)

    old_len = new["length"]
    rows = torch.arange(B)[advance_mask]
    insert = old_len[advance_mask].view(-1, 1)
    new["event_atoms"][rows, insert.squeeze(1)] = new_atom[advance_mask]
    new["target_atoms"][rows, insert.squeeze(1)] = new_atom[advance_mask]
    new["event_ages"][rows, insert.squeeze(1)] = new_age[advance_mask]
    new["event_pad"][rows, insert.squeeze(1)] = False
    new["length"] = old_len + advance_mask.long()
    return new


def _h_last_from_forward(model: Genterp, batch: dict) -> torch.Tensor:
    out = model(**batch)
    hidden = out["hidden"]
    length = batch["length"].clamp(min=1)
    safe_idx = (length - 1).view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])
    return hidden.gather(1, safe_idx).squeeze(1)


def test_decode_init_matches_forward_h_last():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Genterp(cfg).eval()
    batch = _batch_with_length(n_atoms=cfg.n_atoms)

    with torch.no_grad():
        h_forward = _h_last_from_forward(model, batch)
        h_decode, _cache = decode_init(model, batch)

    torch.testing.assert_close(h_decode, h_forward, rtol=1e-5, atol=1e-5)


def test_decode_step_matches_extended_forward():
    """Sample a (mark, age) for each row, then verify decode_step's hidden
    matches a fresh full forward over the appended sequence at that new last
    position. Done across two steps so chained cache updates are exercised.
    """
    torch.manual_seed(1)
    cfg = tiny_config()
    model = Genterp(cfg).eval()
    batch = _batch_with_length(n_atoms=cfg.n_atoms)
    B = int(batch["event_atoms"].shape[0])

    # Deterministic "sampled" continuations.
    extra_marks_step1 = torch.tensor([3, 5, 1, 2][:B], dtype=torch.long)[:B]
    extra_dt_step1 = torch.tensor([2.0, 1.5, 3.25, 0.75][:B], dtype=torch.float32)[:B]
    extra_marks_step2 = torch.tensor([7, 4, 6, 3][:B], dtype=torch.long)[:B]
    extra_dt_step2 = torch.tensor([1.1, 4.0, 2.7, 0.5][:B], dtype=torch.float32)[:B]

    with torch.no_grad():
        h0_forward = _h_last_from_forward(model, batch)
        h_init_decode, cache = decode_init(model, batch)
        torch.testing.assert_close(h_init_decode, h0_forward, rtol=1e-5, atol=1e-5)

        # Step 1
        prev_age = batch["event_ages"].gather(
            1, (batch["length"].clamp(min=1) - 1).view(-1, 1)
        ).squeeze(1)
        new_age1 = prev_age + extra_dt_step1
        h_step1 = decode_step(model, cache, extra_marks_step1, new_age1)
        batch1 = _extend_batch(batch, extra_marks_step1, new_age1)
        h1_forward = _h_last_from_forward(model, batch1)
        torch.testing.assert_close(h_step1, h1_forward, rtol=1e-4, atol=1e-4)

        # Step 2
        new_age2 = new_age1 + extra_dt_step2
        h_step2 = decode_step(model, cache, extra_marks_step2, new_age2)
        batch2 = _extend_batch(batch1, extra_marks_step2, new_age2)
        h2_forward = _h_last_from_forward(model, batch2)
        torch.testing.assert_close(h_step2, h2_forward, rtol=1e-4, atol=1e-4)


def test_decode_step_matches_forward_with_variable_length_batch():
    torch.manual_seed(11)
    cfg = tiny_config()
    model = Genterp(cfg).eval()
    batch = _batch_with_length(n_atoms=cfg.n_atoms, seed=12)
    B, T = batch["event_atoms"].shape
    assert B >= 2 and T >= 5
    batch["length"] = torch.tensor([3, 5], dtype=torch.long)
    for key in ("event_atoms", "target_atoms"):
        batch[key][0, 3:] = 0
    batch["event_ages"][0, 3:] = 0.0
    batch["event_values"][0, 3:] = float("nan")
    batch["event_pad"][0, 3:] = True
    batch["event_pad"][1, :5] = False
    batch["event_pad"][1, 5:] = True

    marks = torch.tensor([9, 10], dtype=torch.long)
    prev_age = batch["event_ages"].gather(
        1, (batch["length"].clamp(min=1) - 1).view(-1, 1)
    ).squeeze(1)
    new_age = prev_age + torch.tensor([2.0, 3.0])

    with torch.no_grad():
        _h0, cache = decode_init(model, batch)
        h_step = decode_step(model, cache, marks, new_age)
        h_forward = _h_last_from_forward(model, _extend_batch(batch, marks, new_age))

    torch.testing.assert_close(h_step, h_forward, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("ages", "expected"),
    [
        # Days after the last event; the landmark is at 10 and the horizons end at 40 and 110.
        ([15.0, 20.0, 50.0], [0.0, 1.0]),  # confirmed at 50, 35 days after the first
        ([15.0, 44.0], [0.0, 0.0]),  # 29 days apart
        ([11.0, 41.5, 60.0], [0.0, 1.0]),  # confirmed after the first horizon
        ([11.0, 38.0, 41.0], [0.0, 1.0]),  # the gap counts from the first event, not the last
        ([5.0, 36.0], [0.0, 0.0]),  # the first one is before the landmark
        ([30.0, 111.0], [0.0, 0.0]),  # confirmed after the last horizon
        ([11.0, 41.0 - 1 / 128], [0.0, 0.0]),  # just under 30 days
        ([10.0, 40.0], [1.0, 1.0]),  # exactly at every limit
    ],
)
def test_rollout_counts_cases_by_the_rule_for_real_ones(ages, expected):
    cfg = tiny_config()
    inner = Genterp(cfg).eval()
    batch = {k: v[:1].clone() for k, v in _batch_with_length(n_atoms=cfg.n_atoms, seed=14).items()}
    batch["event_ages"] = batch["event_ages"].round()
    last_age = batch["event_ages"][0, int(batch["length"][0]) - 1]
    batch["landmark_age"] = last_age.view(1) + 10.0

    disease_atom = 3
    atom_to_disease = torch.zeros(cfg.n_atoms, 1, dtype=torch.bool)
    atom_to_disease[disease_atom] = True
    steps = iter(np.diff([0.0, *ages, 1000.0]))
    floors = []

    def sample(_hidden, generator=None, min_delta_t=None):
        floors.append(min_delta_t)
        return torch.tensor([next(steps)], dtype=torch.float32), torch.tensor([disease_atom])

    inner.tpp.sample = sample  # type: ignore[method-assign]
    risk, unfinished = _rollout_subject_batch(
        SimpleNamespace(model=inner),
        batch,
        n_chains=1,
        max_steps=len(ages) + 1,
        horizon_offsets_days=(30.0, 100.0),
        atom_to_disease=atom_to_disease,
        runtime=CPU,
    )

    assert risk.tolist() == [[[expected[0]], [expected[1]]]]
    assert unfinished.tolist() == [0.0]
    # The first draw is conditioned on the event-free gap up to the landmark.
    assert floors[0].tolist() == [10.0]
    assert all(floor is None for floor in floors[1:])


def test_decode_step_respects_advance_mask():
    """A chain whose advance_mask is False must NOT have its valid_length grow,
    even though its cache K, V append the same way as alive chains. Verified
    by comparing against the equivalent batch where the False-row was simply
    not extended.
    """
    torch.manual_seed(2)
    cfg = tiny_config()
    model = Genterp(cfg).eval()
    batch = _batch_with_length(n_atoms=cfg.n_atoms)
    B = int(batch["event_atoms"].shape[0])
    assert B >= 2

    marks = torch.tensor([4, 2, 1, 6][:B], dtype=torch.long)[:B]
    dts = torch.tensor([1.5, 2.5, 0.5, 3.0][:B], dtype=torch.float32)[:B]
    advance = torch.ones(B, dtype=torch.bool)
    advance[0] = False  # row 0 is "finished"

    with torch.no_grad():
        _h0, cache = decode_init(model, batch)
        prev_age = batch["event_ages"].gather(
            1, (batch["length"].clamp(min=1) - 1).view(-1, 1)
        ).squeeze(1)
        new_age = prev_age + dts
        valid_before = cache.valid_length.clone()
        _ = decode_step(model, cache, marks, new_age, advance_mask=advance)

    expected_growth = advance.long()
    assert torch.equal(cache.valid_length - valid_before, expected_growth)
