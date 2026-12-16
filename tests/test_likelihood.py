"""The time likelihood, its compensator, and who counts as censored."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
import torch

from genterp import Genterp
from genterp.data import (
    ROLE_DEATH,
    CohortDataset,
    _drop_events,
    collate,
    split_static_and_events,
)
from genterp.eval_cindex import _compute_disease_risks
from tests._factories import make_batch, tiny_config

DAY = 86400


def _write_long_subject(tmp_path, n_events: int = 20) -> None:
    pl.DataFrame(
        {
            "subject_id": [1] * n_events,
            "time_seconds": [DAY * (i + 1) for i in range(n_events)],
            "atom": [i + 1 for i in range(n_events)],
            "value": [None] * n_events,
            "role": [0] * n_events,
        },
        schema_overrides={"value": pl.Float64},
    ).write_parquet(tmp_path / "events.parquet")
    pl.DataFrame(
        {
            "subject_id": [1],
            "start": [0],
            "end": [n_events - 1],
            "sex": [0],
            "birth_seconds": [0],
            "censor_seconds": [DAY * 1000],
        }
    ).write_parquet(tmp_path / "subjects.parquet")


def test_only_the_window_that_reaches_the_end_of_the_record_is_censored(tmp_path, monkeypatch):
    _write_long_subject(tmp_path)
    ds = CohortDataset(tmp_path, max_events=5, window_policy="random")

    monkeypatch.setattr(np.random, "randint", lambda low, high: 4)
    middle = ds[0]
    monkeypatch.setattr(np.random, "randint", lambda low, high: 15)
    last = ds[0]

    assert middle["event_atoms"] == [5, 6, 7, 8, 9]
    assert math.isnan(middle["censor_age_days"])
    assert last["event_atoms"] == [16, 17, 18, 19, 20]
    assert last["censor_age_days"] == 1000.0


def test_loss_leaves_out_the_survival_term_for_windows_that_stop_mid_record():
    cfg = tiny_config(n_atoms=32)
    torch.manual_seed(0)
    model = Genterp(cfg).eval()
    batch = make_batch(B=2, T=8, n_atoms=cfg.n_atoms)
    batch["event_pad"][:, 6:] = True
    full = model.loss(**batch)
    batch["censor_age"] = batch["censor_age"].clone()
    batch["censor_age"][0] = float("nan")
    partial = model.loss(**batch)

    assert full["n_censor"].item() == 2
    assert partial["n_censor"].item() == 1
    torch.testing.assert_close(partial["time_nll"], full["time_nll"])
    partial["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_dropping_events_never_removes_a_timestamp():
    np.random.seed(0)
    times = np.array([0, 0, 0, 5, 9, 9, 12], dtype=np.int32)
    for _ in range(50):
        kept = _drop_events(np.arange(7), times, drop_prob=0.9)
        assert np.unique(times[kept]).tolist() == [0, 5, 9, 12]
        assert (np.diff(kept) > 0).all()


def test_events_after_the_day_of_death_are_not_events():
    times = np.array([0, 10 * DAY, 20 * DAY, 20 * DAY + 3600, 25 * DAY])
    roles = np.array([10, 0, ROLE_DEATH, 0, 0])
    static_idx, event_idx, _ = split_static_and_events(np.arange(1, 6), times, roles, 0.0)

    assert static_idx.tolist() == [0]
    assert event_idx.tolist() == [1, 2, 3]


def _one_transition_batch(delta: float, *, censored: bool) -> dict:
    batch = collate(
        [
            {
                "sex": 0,
                "static_atoms": [1],
                "event_atoms": [2] if censored else [2, 3],
                "event_ages": np.array([0.0] if censored else [0.0, delta], dtype=np.float32),
                "event_values": np.full(1 if censored else 2, np.nan, dtype=np.float32),
                "censor_age_days": delta if censored else float("nan"),
            }
        ]
    )
    return batch


def test_time_density_and_survival_are_one_distribution():
    """-d/dt S(t) = p(t), and p integrates to 1 - S over any window."""
    cfg = tiny_config(n_atoms=32)
    torch.manual_seed(1)
    model = Genterp(cfg).eval()
    edges = np.exp(np.linspace(math.log(0.05), math.log(20.0), 400))
    with torch.no_grad():
        log_p = [-model.loss(**_one_transition_batch(t, censored=False))["time_nll"].item() for t in edges]
        surv = [math.exp(-model.loss(**_one_transition_batch(t, censored=True))["censor_nll"].item()) for t in edges[[0, -1]]]
    mass = np.trapezoid(np.exp(log_p), edges)

    assert 0.05 < mass < 1.0
    assert mass == pytest.approx(surv[0] - surv[1], abs=2e-3)


def test_sampling_past_an_event_free_gap_follows_the_conditional_law():
    """If T ~ p(t | T > gap), then S(T) / S(gap) is uniform on (0, 1)."""
    cfg = tiny_config(n_atoms=32)
    torch.manual_seed(2)
    model = Genterp(cfg).eval()
    n, gap = 20_000, 2.0
    hidden = torch.randn(1, cfg.dim).expand(n, -1)
    delta, _ = model.tpp.sample(hidden, min_delta_t=torch.full((n,), gap))
    log_w, mu, log_sigma = (p[0].detach().double() for p in model.tpp.time_params(hidden[:1]))

    def survival(t: torch.Tensor) -> torch.Tensor:
        z = (t.double().log().unsqueeze(-1) - mu) / log_sigma.exp()
        return (log_w.exp() * torch.special.ndtr(-z)).sum(-1)

    u = (survival(delta) / survival(torch.tensor([gap]))).sort().values
    ks = (u - (torch.arange(n, dtype=torch.float64) + 0.5) / n).abs().max().item()

    assert (delta >= gap * (1 - 1e-5)).all()
    assert ks < 1.95 / n**0.5  # exceeded once in 1,000 draws of a correct sampler


def test_sampling_past_a_gap_deep_in_the_tail_is_finite():
    cfg = tiny_config(n_atoms=32)
    model = Genterp(cfg).eval()
    with torch.no_grad():
        model.tpp.time_proj.weight.zero_()
        model.tpp.time_proj.bias.zero_()
        model.tpp.time_proj.bias[2 * cfg.n_time_mix :] = -5.0
    delta, _ = model.tpp.sample(torch.zeros(64, cfg.dim), min_delta_t=torch.full((64,), 3000.0))

    assert torch.isfinite(delta).all()
    assert (delta >= 2999.0).all() and (delta < 3100.0).all()


class _Wrapper(torch.nn.Module):
    def __init__(self, inner: Genterp):
        super().__init__()
        self.model = inner


def test_disease_risk_matches_brute_force_integral():
    cfg = tiny_config(n_atoms=32)
    torch.manual_seed(3)
    inner = Genterp(cfg).eval()
    hidden = torch.randn(2, cfg.dim)
    gap = torch.tensor([3.0, 40.0])
    atoms = torch.tensor([2, 5, 9])
    membership = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    horizon = 200.0
    with torch.no_grad():
        score, _, total = _compute_disease_risks(
            _Wrapper(inner), hidden, gap, atoms, membership, horizon, n_grid=200
        )
        for row in range(2):
            t = torch.linspace(float(gap[row]), float(gap[row]) + horizon, 100_001, dtype=torch.float64)
            log_w, mu, log_sigma = (p[row].double() for p in inner.tpp.time_params(hidden))
            mix = torch.distributions.MixtureSameFamily(
                torch.distributions.Categorical(logits=log_w),
                torch.distributions.LogNormal(mu, log_sigma.exp()),
            )
            hazard = mix.log_prob(t).exp() / (1.0 - mix.cdf(t))
            mark_p = inner.tpp.mark_log_probs(hidden[row].expand(t.numel(), -1), t.float())[:, atoms].double().exp()
            expected_total = torch.trapezoid(hazard, t)
            expected = torch.trapezoid(hazard.unsqueeze(-1) * (mark_p @ membership.T.double()), t, dim=0)

            assert total[row].item() == pytest.approx(expected_total.item(), rel=1e-3)
            torch.testing.assert_close(score[row], expected / expected_total.sqrt(), rtol=5e-3, atol=0.0)
