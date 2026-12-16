"""Monte-Carlo trajectory C-index — the model is asked to *simulate*, not integrated.

``eval_cindex.py`` integrates the risk in closed form and holds the hidden state
fixed for ten years. This module lets the model simulate instead:

  1. For every eligible subject, replicate the prefix to N parallel chains.
  2. At each step every chain samples (Δt, mark) from the TPP head and
     appends the event through the KV cache to obtain a fresh ``h_last``.
     The first Δt is conditioned on exceeding the gap between the last
     recorded event and the landmark, which is known to be event-free.
  3. A chain is "finished" once its cumulative simulated Δt exceeds the
     horizon. The risk of a disease is the fraction of chains that become a
     case within the horizon, by the rule for real cases: two events of the
     disease at least 30 days apart.

A chain also stops after ``max_steps`` events. For subjects with many events
per year that happens long before the horizon, so the share of chains cut
short is reported as ``unfinished_chain_frac``. A long-horizon C-index with a
high share really measures a shorter window.

So one sampled diagnosis can lead to the next, and competing risks compete.

Run it with ``python -m genterp.eval_rollout``, or add ``--tiny``.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from genterp.data import collate
from genterp.decode import decode_init, decode_step
from genterp.eval_cindex import (
    BOOTSTRAP_RESAMPLES,
    CASE_GAP_DAYS,
    CindexCohort,
    cindex_by_disease,
    disease_table,
    load_for_eval,
    mean_cindex,
    print_leaderboard,
)
from genterp.runtime import TorchRuntime

# Memory grows with N_CHAINS * SUBJECT_BATCH; these fit a 32-GB GPU.
N_CHAINS = 64
MAX_STEPS = 80
SUBJECT_BATCH = 4
# Each chain runs to the longest horizon and is read off at the shorter ones.
HORIZON_YEARS: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0)


def _expand_to_chains(batch: dict, n_chains: int, device: torch.device) -> dict:
    """Repeat each subject's row ``n_chains`` times."""
    def rep(x: torch.Tensor) -> torch.Tensor:
        return x.to(device).repeat_interleave(n_chains, dim=0)

    return {
        "static_atoms": rep(batch["static_atoms"]),
        "static_pad": rep(batch["static_pad"]),
        "sex": rep(batch["sex"]),
        "event_atoms": rep(batch["event_atoms"]),
        "target_atoms": rep(batch["target_atoms"]),
        "event_ages": rep(batch["event_ages"].float()),
        "event_values": rep(batch["event_values"].float()),
        "event_pad": rep(batch["event_pad"]),
        "censor_age": rep(batch["censor_age"].float()),
        "length": rep(batch["length"]).to(torch.long),
        "landmark_age": rep(batch["landmark_age"].float()),
    }


@torch.no_grad()
def _rollout_subject_batch(
    model: torch.nn.Module,
    batch: dict,
    *,
    n_chains: int,
    max_steps: int,
    horizon_offsets_days: tuple[float, ...],
    atom_to_disease: torch.Tensor,
    runtime: TorchRuntime,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run KV-cached rollouts for one subject mini-batch.

    Returns ``(risk, unfinished)``: the risk by subject, horizon and disease, and
    each subject's share of chains that ran out of steps before the longest horizon.
    """
    inner = model.model
    device = runtime.device
    B = int(batch["event_atoms"].shape[0])
    n_diseases = atom_to_disease.shape[1]
    n_horizons = len(horizon_offsets_days)

    expanded = _expand_to_chains(batch, n_chains, device)
    BC = B * n_chains

    last_event_age = expanded["event_ages"].gather(
        1, (expanded["length"].clamp(min=1) - 1).unsqueeze(1)
    ).squeeze(1)
    landmark_age = expanded["landmark_age"]
    offsets = torch.tensor(horizon_offsets_days, device=device, dtype=landmark_age.dtype)
    max_horizon_age = landmark_age + float(offsets.max().item())
    # (n_horizons, BC): per-chain absolute age at each horizon boundary.
    horizon_ages = landmark_age.unsqueeze(0) + offsets.unsqueeze(1)

    # By chain and disease: the age at the first event, and at the one that confirms the case.
    never = torch.tensor(float("inf"), device=device)
    first_age = never.expand(BC, n_diseases)
    case_age = first_age
    finished = torch.zeros(BC, dtype=torch.bool, device=device)
    current_age = last_event_age.clone()

    with runtime.autocast():
        h_last, cache = decode_init(inner, expanded)

    for step in range(max_steps):
        if finished.all():
            break
        observed_gap = landmark_age - last_event_age if step == 0 else None
        delta_t, mark = inner.tpp.sample(h_last.float(), min_delta_t=observed_gap)
        delta_t = delta_t.clamp(min=1e-3)
        new_age = current_age + delta_t

        alive = ~finished
        # A chain past the longest horizon stops.
        in_max_horizon = alive & (new_age <= max_horizon_age)

        counts = in_max_horizon & (new_age >= landmark_age)
        hit_age = torch.where(atom_to_disease[mark] & counts.unsqueeze(1), new_age.unsqueeze(1), never)
        first_age = torch.minimum(first_age, hit_age)
        confirmed = hit_age - first_age >= CASE_GAP_DAYS
        case_age = torch.minimum(case_age, torch.where(confirmed, hit_age, never))

        with runtime.autocast():
            h_last = decode_step(inner, cache, mark, new_age, advance_mask=in_max_horizon)
        current_age = torch.where(in_max_horizon, new_age, current_age)
        finished = finished | (new_age > max_horizon_age)

    is_case = case_age.unsqueeze(0) <= horizon_ages.unsqueeze(-1)
    risk = is_case.view(n_horizons, B, n_chains, n_diseases).float().mean(dim=2)
    unfinished = (~finished).view(B, n_chains).float().mean(dim=1)
    return risk.transpose(0, 1), unfinished


def score_rollout_risks(
    model: torch.nn.Module, cohort: CindexCohort, runtime: TorchRuntime, *, progress_every: int = 0
) -> tuple[np.ndarray, float]:
    """Return ``(risks, unfinished_frac)``.

    ``risks`` has shape (subjects, horizons, diseases), and ``unfinished_frac`` is
    the share of chains that hit ``MAX_STEPS`` before the longest horizon.
    """
    table = torch.from_numpy(disease_table(cohort.diseases, model.model.cfg.n_atoms)).to(runtime.device)
    loader = DataLoader(cohort.dataset, batch_size=SUBJECT_BATCH, collate_fn=collate)
    risks, unfinished = [], []
    started = time.monotonic()
    for step, batch in enumerate(loader, start=1):
        risk, unfinished_share = _rollout_subject_batch(
            model,
            batch,
            n_chains=N_CHAINS,
            max_steps=MAX_STEPS,
            horizon_offsets_days=tuple(years * 365.25 for years in HORIZON_YEARS),
            atom_to_disease=table,
            runtime=runtime,
        )
        risks.append(risk.double().cpu().numpy())
        unfinished.append(unfinished_share.double().cpu().numpy())
        if progress_every and step % progress_every == 0:
            done = step * SUBJECT_BATCH
            print(f"  rollout {done:,}/{len(cohort.subjects):,} subjects ({done / (time.monotonic() - started):.2f} subj/s)")
    return np.concatenate(risks), float(np.concatenate(unfinished).mean())


def main(argv: list[str] | None = None) -> None:
    logger, runtime, runs_dir, final, model, cohort = load_for_eval("eval_rollout", argv)
    logger.log("rollouts", f"n_chains={N_CHAINS} max_steps={MAX_STEPS} subject_batch={SUBJECT_BATCH}")
    risks, unfinished_frac = score_rollout_risks(
        model, cohort, runtime, progress_every=max(1, (len(cohort.subjects) // SUBJECT_BATCH) // 40)
    )
    results = cindex_by_disease(cohort, risks, HORIZON_YEARS, BOOTSTRAP_RESAMPLES)
    logger.log("rollouts scored", f"{unfinished_frac:.1%} of chains stopped before {max(HORIZON_YEARS):g} years")

    def c_at(horizon: int):
        return lambda m: "nan" if (c := m["per_horizon"][horizon]["c_index"]) is None else f"{c:.3f}"

    print_leaderboard(results, [
        ("eligible", 8, lambda m: f"{m['n_eligible']:,}"),
        ("events", 6, lambda m: f"{m['events']:,}"),
        ("inc%", 6, lambda m: f"{m['incidence_pct']:.2f}"),
        *((f"C@{years:g}y", 6, c_at(h)) for h, years in enumerate(HORIZON_YEARS)),
    ])
    summary = mean_cindex(results)
    print(f"mean C-index: {summary}")

    out_json = runs_dir / "cindex_rollout_results.json"
    out_json.write_text(json.dumps({
        "run_dir": str(runs_dir),
        "final_model": str(final),
        "horizon_years": list(HORIZON_YEARS),
        "n_chains": N_CHAINS,
        "max_steps": MAX_STEPS,
        "subject_batch": SUBJECT_BATCH,
        "unfinished_chain_frac": unfinished_frac,
        "results": results,
        "summary": summary,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
