"""Incident-disease C-index on the held-out test cohort.

Each test subject gets a landmark: the latest age that leaves ten years of
follow-up, kept between 40 and 85 years. The model sees the events before it.
Subjects need half a year of record before the landmark, a last event at most
five years before it, and one year of follow-up after it.

A disease is a SNOMED concept with all its descendants in the cohort. A case has
two events of it after the landmark, at least 30 days apart (the phecode rule).
Whoever had one before the landmark is left out for that disease. A disease
that hardly occurs in one sex is scored among people of the other sex only:
telling women from men is no prediction of prostate cancer.

The score is built from the marked TPP:

    Λ_set   = ∫_{gap}^{gap+HORIZON} λ(Δt | h) · Σ_{a∈set} p_mark(a | h, Δt) dΔt
    score   = Λ_set / sqrt(Λ_total)

where gap = landmark_age - last_event_age, λ is the hazard of the next event
and Λ_total is its integral over the same window. The square root is an
empirical compromise between ranking by Λ_set, which rewards any patient with
frequent visits, and by the pure share Λ_set / Λ_total. The score is only a
ranking: it is not a probability and says nothing about calibration.

Two approximations matter. h is frozen at the last event before the landmark
for the whole horizon, and λ is the hazard of the *next* timestamp only, so
the extra atoms recorded at one timestamp are not counted.

Run it with ``python -m genterp.eval_cindex``, or add ``--tiny``. Training
scores a sample of the validation cohort with the same functions.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sksurv.metrics import concordance_index_censored
from torch.utils.data import DataLoader, Dataset

from genterp.data import (
    PAD_ATOM,
    AtomVocab,
    EventStore,
    collate,
    split_static_and_events,
)
from genterp.progress import ProgressLogger, count_parameters
from genterp.runtime import TorchRuntime, configure_torch_runtime, move_batch_to_device
from genterp.train import GenterpForCausalLM, final_model_path
from genterp.vocab import newest_etl_cache

LANDMARK_AGE_MIN_DAYS = 40.0 * 365.25
LANDMARK_AGE_MAX_DAYS = 85.0 * 365.25
HORIZON_YEARS = 10.0
HORIZON_DAYS = HORIZON_YEARS * 365.25
MIN_FOLLOWUP_DAYS = 365.25
MAX_GAP_DAYS = 5.0 * 365.25
MIN_PRE_LANDMARK_HISTORY_DAYS = 180.0
CASE_GAP_DAYS = 30.0
ONE_SEX_RATE_RATIO = 0.05  # A sex with a lower share of the other sex's rate is not at risk.
MIN_EVENTS_FOR_C_SUMMARY = 30            # mean-C ignores diseases below this
DEFAULT_SWEEP_TOP_N = 50
BOOTSTRAP_RESAMPLES = 500
N_QUAD_POINTS = 24
EVAL_BATCH_SIZE = 16
DATALOADER_WORKERS = 2
MAX_EVENTS = 4096


@dataclass
class Disease:
    name: str
    atoms: set[int]
    info: dict[str, object]  # for the results file


@dataclass
class SubjectIndex:
    subject_id: int
    start: int
    end: int
    birth_seconds: float
    sex: int
    landmark_age_days: float
    gap_to_landmark_days: float  # from the last event before the landmark
    censor_age_days: float


def _build_subject_index(events: EventStore, etl_dir: Path, *, split: str = "test") -> list[SubjectIndex]:
    rows = [r for r in pq.read_table(etl_dir / "subjects.parquet").to_pylist() if r["split"] == split]
    eligible: list[SubjectIndex] = []
    skipped: Counter[str] = Counter()
    for r in rows:
        start, end = int(r["start"]), int(r["end"])
        birth_seconds = float(r["birth_seconds"])
        n_rows = end - start + 1
        if n_rows <= 1:
            skipped["no history"] += 1
            continue
        # Only rows the model sees as events count as history. Race and
        # ethnicity rows sit at birth, so including them made every history
        # look decades long; PAD rows made the gap to the landmark too short.
        _, event_idx, ages_days = split_static_and_events(
            events.atom.slice(start, n_rows).to_numpy(),
            events.time_seconds.slice(start, n_rows).to_numpy(),
            events.role.slice(start, n_rows).to_numpy(),
            birth_seconds,
        )
        ages_days = ages_days[event_idx]
        censor_age = (float(r["censor_seconds"]) - birth_seconds) / 86400.0
        landmark_age = float(np.clip(censor_age - HORIZON_DAYS, LANDMARK_AGE_MIN_DAYS, LANDMARK_AGE_MAX_DAYS))
        before = ages_days[ages_days < landmark_age]
        if ages_days.size and censor_age - landmark_age < MIN_FOLLOWUP_DAYS:
            skipped["short follow-up"] += 1
        elif before.size == 0:
            skipped["no history"] += 1
        elif landmark_age - before[0] < MIN_PRE_LANDMARK_HISTORY_DAYS:
            skipped["short history"] += 1
        elif landmark_age - before[-1] > MAX_GAP_DAYS:
            skipped["long gap before the landmark"] += 1
        else:
            eligible.append(SubjectIndex(
                subject_id=int(r["subject_id"]),
                start=start,
                end=end,
                birth_seconds=birth_seconds,
                sex=int(r["sex"]),
                landmark_age_days=landmark_age,
                gap_to_landmark_days=float(landmark_age - before[-1]),
                censor_age_days=censor_age,
            ))
    print(f"[eval_cindex] split={split} subjects={len(rows):,} eligible={len(eligible):,} skipped={dict(skipped)}")
    return eligible


class LandmarkDataset(Dataset):
    """The events before each subject's landmark, in the form that ``collate`` takes."""

    def __init__(self, events: EventStore, subjects: list[SubjectIndex], max_events: int):
        self.events = events
        self.subjects = subjects
        self.max_events = max_events

    def __len__(self) -> int:
        return len(self.subjects)

    def __getitem__(self, idx: int) -> dict:
        s = self.subjects[idx]
        n_rows = s.end - s.start + 1
        atoms = self.events.atom.slice(s.start, n_rows).to_numpy()
        times = self.events.time_seconds.slice(s.start, n_rows).to_numpy()
        values = self.events.value.slice(s.start, n_rows).to_numpy()
        roles = self.events.role.slice(s.start, n_rows).to_numpy()
        static_idx, event_idx, delta_days = split_static_and_events(atoms, times, roles, s.birth_seconds)
        event_idx_local = event_idx[delta_days[event_idx] < s.landmark_age_days][-self.max_events:]
        return {
            "sex": s.sex,
            "static_atoms": atoms[static_idx].astype(np.int64).tolist(),
            "event_atoms": atoms[event_idx_local].astype(np.int64).tolist(),
            "event_ages": delta_days[event_idx_local].astype(np.float32),
            "event_values": values[event_idx_local].astype(np.float32),
            "censor_age_days": float(s.censor_age_days),
            "landmark_age_days": float(s.landmark_age_days),
            "length": int(event_idx_local.size),
        }


def load_diseases(etl_dir: Path, vocab: AtomVocab, top_n: int = DEFAULT_SWEEP_TOP_N) -> list[Disease]:
    """The diseases of the OHDSI Phenotype Library that most people in the cohort have.

    scripts/aou_etl.py picks them: reference cohorts that start from a diagnosis
    and consist of one concept under SNOMED's "Disease". OMOP's concept classes
    cannot tell a disease from a symptom.

    A rare descendant can collapse into an ancestor that sits outside the
    disease, or above it. Such an atom also fires for unrelated diagnoses, so
    an atom belongs to the disease only if every code that maps to it does.
    """
    codes_path, closure_path = newest_etl_cache(etl_dir)
    code_of = {int(cid): str(code) for cid, code, *_ in json.loads(codes_path.read_text())}
    cid_of = {code: cid for cid, code in code_of.items()}
    closure = json.loads(closure_path.read_text())
    coverage = {int(cid): int(people) for cid, people in closure["coverage"]}
    descendants: dict[int, set[int]] = defaultdict(set)
    for cid, ancestors in closure["ancestors"]:
        descendants[int(cid)].add(int(cid))
        for ancestor, *_ in ancestors:
            descendants[int(ancestor)].add(int(cid))
    codes_by_atom: dict[int, set[str]] = defaultdict(set)
    for code, atom in vocab.code_to_atom.items():
        codes_by_atom[atom].add(code)

    listed = json.loads((codes_path.parent / "ohdsi_disease_phenotypes.json").read_text())
    known = [entry for entry in listed if entry["concept_code"] in cid_of]
    known.sort(key=lambda entry: coverage.get(cid_of[entry["concept_code"]], 0), reverse=True)
    diseases = []
    for entry in known[:top_n]:
        root = entry["concept_code"]
        codes = {code_of[cid] for cid in descendants[cid_of[root]] if cid in code_of}
        touched = {vocab.encode(code) for code in codes} - {PAD_ATOM}
        atoms = {atom for atom in touched if codes_by_atom[atom] <= codes}
        if not atoms:
            continue
        diseases.append(Disease(str(entry["concept_name"] or root), atoms, {
            "root_code": root,
            "root_cid": cid_of[root],
            "n_descendant_cids": len(descendants[cid_of[root]]),
            "n_atoms": len(atoms),
            "n_mixed_atoms_excluded": len(touched - atoms),
            "sample_codes": [code for code in sorted(codes) if vocab.encode(code) in atoms][:4],
            "cohort_coverage": coverage.get(cid_of[root], 0),
        }))
    print(f"[eval_cindex] diseases: listed={len(listed):,} in this cohort={len(known):,} used={len(diseases):,}")
    return diseases


def disease_table(diseases: list[Disease], n_atoms: int) -> np.ndarray:
    """Which atom belongs to which disease, as (n_atoms, n_diseases) booleans."""
    table = np.zeros((n_atoms, len(diseases)), dtype=bool)
    for column, disease in enumerate(diseases):
        table[sorted(disease.atoms), column] = True
    return table


def _build_outcome_table(
    events: EventStore, subjects: list[SubjectIndex], diseases: list[Disease], n_atoms: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(time_to_event, observed, prior_case)``, each by subject and disease.

    The time is in days from the landmark to the event that makes a case, or to
    the end of observation or of the horizon.
    """
    in_disease = disease_table(diseases, n_atoms)
    shape = (len(subjects), len(diseases))
    time_to_event = np.empty(shape, dtype=np.float64)
    observed = np.zeros(shape, dtype=bool)
    prior_case = np.zeros(shape, dtype=bool)
    for i, s in enumerate(subjects):
        n_rows = s.end - s.start + 1
        atoms = events.atom.slice(s.start, n_rows).to_numpy()
        ages_days = (events.time_seconds.slice(s.start, n_rows).to_numpy() - s.birth_seconds) / 86400.0
        landmark = s.landmark_age_days
        end = min(s.censor_age_days, landmark + HORIZON_DAYS)
        time_to_event[i] = end - landmark

        before = ages_days < landmark
        prior_case[i] = in_disease[atoms[before]].any(axis=0)
        after = ~before & (ages_days <= end)
        hits = in_disease[atoms[after]]
        for d in np.flatnonzero(hits.any(axis=0) & ~prior_case[i]):
            hit_ages = np.sort(ages_days[after][hits[:, d]])
            confirmed = hit_ages[hit_ages - hit_ages[0] >= CASE_GAP_DAYS]
            if confirmed.size:
                observed[i, d] = True
                time_to_event[i, d] = confirmed[0] - landmark
    return time_to_event, observed, prior_case


def _at_risk(sex: np.ndarray, observed: np.ndarray, prior_case: np.ndarray) -> np.ndarray:
    """Who is scored for which disease: no event before the landmark, and a sex that gets the disease.

    With fewer than ``MIN_EVENTS_FOR_C_SUMMARY`` people who have the disease, a
    difference between the sexes can be chance, and both are scored.
    """
    has_it = observed | prior_case
    rates = np.stack([has_it[sex == code].sum(axis=0) / max(1, (sex == code).sum()) for code in (0, 1)])
    gets_it = (rates >= ONE_SEX_RATE_RATIO * rates.max(axis=0)) | (has_it.sum(axis=0) < MIN_EVENTS_FOR_C_SUMMARY)
    # Code 2, sex not known, counts only for the diseases of both sexes.
    return ~prior_case & np.vstack([gets_it, gets_it.all(axis=0)])[sex]


def _compute_disease_risks(
    model: torch.nn.Module,
    h_last: torch.Tensor,
    gap_to_landmark_days: torch.Tensor,
    flat_atoms_t: torch.Tensor,
    set_membership: torch.Tensor,
    horizon_days: float,
    n_grid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(score, landmark_mark_prob, cum_hazard_total)``.

    The compensator of the next event has a closed form, Λ(a, b) = log S(a) -
    log S(b), so the grid only averages the mark probability inside each
    interval, and Λ_total is exact even for mixture components far narrower
    than a grid step. ``landmark_mark_prob`` is the set's mark probability at
    the landmark, by which the caller ranks when the time head has collapsed.
    """
    B, D = h_last.shape
    tpp = model.model.tpp
    membership = set_membership.t().double()
    h_last = torch.nan_to_num(h_last.float(), nan=0.0, posinf=0.0, neginf=0.0)

    gap = gap_to_landmark_days.double().clamp(min=1.0)
    alpha = torch.linspace(0.0, 1.0, n_grid, device=h_last.device, dtype=torch.float64)
    log_grid = gap.log().unsqueeze(-1) + alpha * ((gap + float(horizon_days)) / gap).log().unsqueeze(-1)

    log_w, mu, log_sigma = (p.double().unsqueeze(1) for p in tpp.time_params(h_last))
    z = (log_grid.unsqueeze(-1) - mu) * (-log_sigma).exp()
    log_surv = torch.logsumexp(log_w + torch.special.log_ndtr(-z), dim=-1)
    d_hazard = -torch.diff(log_surv, dim=-1).clamp(max=0.0)

    h_grid = h_last.unsqueeze(1).expand(B, n_grid, D).reshape(B * n_grid, D)
    mark_p = tpp.mark_log_probs(h_grid, log_grid.exp().reshape(-1).float()).index_select(-1, flat_atoms_t)
    set_p = (mark_p.view(B, n_grid, -1).double().exp()) @ membership

    cum_hazard_set = (0.5 * (set_p[:, :-1] + set_p[:, 1:]) * d_hazard.unsqueeze(-1)).sum(dim=1)
    cum_hazard_total = d_hazard.sum(dim=-1)
    score = cum_hazard_set / cum_hazard_total.clamp(min=1e-300).sqrt().unsqueeze(-1)
    return score, set_p[:, 0], cum_hazard_total


def _harrell_cindex(risks: np.ndarray, time_to_event: np.ndarray, observed: np.ndarray) -> tuple[float, int]:
    """Harrell's C and the number of pairs behind it. A NaN risk would count as a wrong order, so it is left out."""
    valid = np.isfinite(risks) & np.isfinite(time_to_event)
    if valid.sum() < 2 or not (observed & valid).any():
        return float("nan"), 0
    try:
        cindex, concordant, discordant, tied_risk, _ = concordance_index_censored(
            observed[valid], time_to_event[valid], risks[valid]
        )
    except (ValueError, ZeroDivisionError):
        return float("nan"), 0
    n_pairs = int(concordant + discordant + tied_risk)
    return (float(cindex), n_pairs) if n_pairs else (float("nan"), 0)


@dataclass
class CindexCohort:
    subjects: list[SubjectIndex]
    diseases: list[Disease]
    dataset: LandmarkDataset
    loader: DataLoader
    # By subject and disease.
    time_to_event: np.ndarray
    observed: np.ndarray
    prior_case: np.ndarray
    at_risk: np.ndarray

    def landmark_summary(self) -> dict[str, float]:
        years = np.asarray([s.landmark_age_days / 365.25 for s in self.subjects], dtype=np.float64)
        return {
            "mean_years": float(years.mean()),
            "median_years": float(np.median(years)),
            "min_years": float(years.min()),
            "max_years": float(years.max()),
            "p10_years": float(np.percentile(years, 10)),
            "p90_years": float(np.percentile(years, 90)),
        }


def prepare_cindex_cohort(
    etl_dir: Path,
    vocab: AtomVocab,
    *,
    events: EventStore | None = None,
    pin_memory: bool = False,
    max_subjects: int | None = None,
    split: str = "test",
) -> CindexCohort:
    """Find the eligible subjects, the diseases and the outcomes. ``max_subjects`` takes a fixed random sample."""
    if events is None:
        events = EventStore.from_parquet(etl_dir / "events.parquet")
    subjects = _build_subject_index(events, etl_dir, split=split)
    if max_subjects is not None and len(subjects) > max_subjects:
        order = np.random.default_rng(0).permutation(len(subjects))[:max_subjects]
        subjects = [subjects[int(i)] for i in order]
    diseases = load_diseases(etl_dir, vocab)
    if not subjects or not diseases:
        raise ValueError(f"nothing to score: {len(subjects)} eligible {split} subjects, {len(diseases)} diseases")

    time_to_event, observed, prior_case = _build_outcome_table(events, subjects, diseases, len(vocab))
    dataset = LandmarkDataset(events, subjects, max_events=MAX_EVENTS)
    loader = DataLoader(
        dataset, batch_size=EVAL_BATCH_SIZE, num_workers=DATALOADER_WORKERS, pin_memory=pin_memory, collate_fn=collate
    )
    at_risk = _at_risk(np.asarray([s.sex for s in subjects]), observed, prior_case)
    return CindexCohort(subjects, diseases, dataset, loader, time_to_event, observed, prior_case, at_risk)


@torch.no_grad()
def score_risks(
    model: torch.nn.Module, cohort: CindexCohort, runtime: TorchRuntime, *, progress_every: int = 0
) -> np.ndarray:
    """The score of every subject for every disease."""
    device = runtime.device
    table = disease_table(cohort.diseases, model.model.cfg.n_atoms)
    atoms = np.flatnonzero(table.any(axis=1))
    atoms_t = torch.from_numpy(atoms).to(device)
    membership = torch.from_numpy(table[atoms].T.astype(np.float32)).to(device)
    gaps = torch.tensor([s.gap_to_landmark_days for s in cohort.subjects], dtype=torch.float32, device=device)
    risks = np.zeros((len(cohort.subjects), len(cohort.diseases)), dtype=np.float64)
    landmark_p = np.zeros_like(risks)
    cum_hazard = np.zeros(len(cohort.subjects), dtype=np.float64)
    cursor = 0
    nonfinite_hidden = 0
    was_training = model.training
    model.eval()
    try:
        for batch_idx, batch in enumerate(cohort.loader):
            batch = move_batch_to_device(batch, device)
            with runtime.autocast():
                hidden = model.model(
                    static_atoms=batch["static_atoms"],
                    static_pad=batch["static_pad"],
                    sex=batch["sex"],
                    event_atoms=batch["event_atoms"],
                    event_ages=batch["event_ages"],
                    event_pad=batch["event_pad"],
                    target_atoms=batch["target_atoms"],
                    event_values=batch["event_values"],
                    length=batch["length"],
                )["hidden"]
            last = batch["length"].to(device).clamp(min=1) - 1
            h_last = hidden[torch.arange(len(last), device=device), last]
            nonfinite_hidden += int((~torch.isfinite(h_last)).any(dim=-1).sum().item())
            rows = slice(cursor, cursor + len(last))
            score, mark_p, hazard = _compute_disease_risks(
                model, h_last, gaps[rows], atoms_t, membership, HORIZON_DAYS, N_QUAD_POINTS
            )
            risks[rows] = score.cpu().numpy()
            landmark_p[rows] = mark_p.cpu().numpy()
            cum_hazard[rows] = hazard.cpu().numpy()
            cursor = rows.stop
            if progress_every and batch_idx % progress_every == 0:
                print(f"  scored {cursor:,}/{len(cohort.subjects):,} subjects")
    finally:
        model.train(was_training)
    # A collapsed time head predicts no events at all, and the score then ranks
    # by rounding noise. Switch every subject at once: the two scores are on
    # different scales, so mixing them inside one cohort would corrupt the
    # C-index.
    collapsed_frac = float((cum_hazard < 1e-30).mean())
    use_fallback = collapsed_frac > 0.5
    print(
        f"[cindex] subjects={cursor:,} nonfinite_hidden={nonfinite_hidden} "
        f"cum_hazard median={np.median(cum_hazard):.3g} collapsed_frac={collapsed_frac:.3g} "
        f"score={'mark probability at landmark (time head collapsed)' if use_fallback else 'hazard'}"
    )
    return landmark_p if use_fallback else risks


def cindex_by_disease(
    cohort: CindexCohort,
    risks: np.ndarray,
    horizon_years: tuple[float, ...] = (HORIZON_YEARS,),
    bootstrap_resamples: int = 0,
) -> dict[str, dict[str, object]]:
    """Harrell's C per disease, among the subjects at risk of it.

    ``risks`` has shape (subjects, horizons, diseases). The top-level numbers of a
    disease are those of the longest horizon. With ``bootstrap_resamples`` each C
    has a 95% interval from resampled subjects.
    """
    rng = np.random.default_rng(0)
    results: dict[str, dict[str, object]] = {}
    for d, disease in enumerate(cohort.diseases):
        eligible = cohort.at_risk[:, d]
        n_eligible = int(eligible.sum())
        per_horizon = []
        for h, years in enumerate(horizon_years):
            risk = risks[eligible, h, d]
            time = np.minimum(cohort.time_to_event[eligible, d], years * 365.25)
            event = cohort.observed[eligible, d] & (cohort.time_to_event[eligible, d] <= years * 365.25)
            c_index, n_pairs = _harrell_cindex(risk, time, event)
            resampled = []
            for _ in range(bootstrap_resamples if n_eligible > 1 else 0):
                idx = rng.integers(0, n_eligible, size=n_eligible)
                resampled.append(_harrell_cindex(risk[idx], time[idx], event[idx])[0])
            resampled = [c for c in resampled if not math.isnan(c)]
            low, high = np.percentile(resampled, [2.5, 97.5]).tolist() if resampled else (None, None)
            per_horizon.append({
                "horizon_years": years,
                "events": int(event.sum()),
                "incidence_pct": 100.0 * int(event.sum()) / n_eligible if n_eligible else 0.0,
                "c_index": None if math.isnan(c_index) else c_index,
                "n_pairs": n_pairs,
                "c_index_lo": low,
                "c_index_hi": high,
            })
        results[disease.name] = {
            "n_eligible": n_eligible,
            "prior_cases": int(cohort.prior_case[:, d].sum()),
            **max(per_horizon, key=lambda row: row["horizon_years"]),
            "per_horizon": per_horizon,
        }
    return results


def mean_cindex(results: dict[str, dict[str, object]]) -> dict[str, object] | None:
    """The mean over the diseases with enough events for a stable C, or None if there is none."""
    valid = [
        m["c_index"] for m in results.values()
        if m["c_index"] is not None and m["events"] >= MIN_EVENTS_FOR_C_SUMMARY
    ]
    if not valid:
        return None
    return {
        "cindex_mean_well_powered": float(np.mean(valid)),
        "n_well_powered_diseases": len(valid),
        "min_events_threshold": MIN_EVENTS_FOR_C_SUMMARY,
    }


def print_leaderboard(
    results: dict[str, dict[str, object]], columns: list[tuple[str, int, Callable[[dict], str]]]
) -> None:
    """One line per disease, the best predicted first. A column is a title, a width and what to show."""
    names = sorted(results, key=lambda name: -math.inf if results[name]["c_index"] is None else results[name]["c_index"], reverse=True)
    width = min(60, max(map(len, names)))
    print("  ".join([f"{'disease':<{width}}", *(f"{title:>{w}}" for title, w, _ in columns)]))
    for name in names:
        print("  ".join([f"{name[:width]:<{width}}", *(f"{show(results[name]):>{w}}" for _, w, show in columns)]))


def load_for_eval(
    name: str, argv: list[str] | None
) -> tuple[ProgressLogger, TorchRuntime, Path, Path, GenterpForCausalLM, CindexCohort]:
    """Return the logger, the runtime, the run's folder, the final model's folder, the model and the test cohort."""
    parser = argparse.ArgumentParser(description=f"{name} on the test cohort.")
    parser.add_argument("--tiny", action="store_true", help="Use runs-tiny/ instead of runs/.")
    tiny = parser.parse_args(argv).tiny
    logger = ProgressLogger(name)
    runtime = configure_torch_runtime()
    runs_dir = Path.home() / "genterp" / ("runs-tiny" if tiny else "runs")
    etl_dir = Path.home() / "genterp" / "etl"
    final = final_model_path(runs_dir)
    if final is None:
        raise SystemExit(f"no final model under {runs_dir}; run genterp.train first")
    model = GenterpForCausalLM.from_pretrained(final).to(runtime.device).eval().requires_grad_(False)
    logger.log("model loaded", f"device={runtime} path={final} params={count_parameters(model):,}")
    vocab = AtomVocab(dict(json.loads((etl_dir / "vocab.json").read_text())))
    cohort = prepare_cindex_cohort(etl_dir, vocab, pin_memory=runtime.is_cuda)
    logger.log("cohort ready", f"subjects={len(cohort.subjects):,} diseases={len(cohort.diseases)}")
    return logger, runtime, runs_dir, Path(final), model, cohort


def main(argv: list[str] | None = None) -> None:
    logger, runtime, runs_dir, final, model, cohort = load_for_eval("eval_cindex", argv)
    risks = score_risks(model, cohort, runtime, progress_every=max(1, len(cohort.loader) // 40))
    results = cindex_by_disease(cohort, risks[:, None], bootstrap_resamples=BOOTSTRAP_RESAMPLES)
    logger.log("scored")

    def c_with_interval(m: dict) -> str:
        if m["c_index"] is None:
            return "nan"
        if m["c_index_lo"] is None:
            return f"{m['c_index']:.3f}"
        return f"{m['c_index']:.3f} [{m['c_index_lo']:.3f},{m['c_index_hi']:.3f}]"

    print_leaderboard(results, [
        ("eligible", 8, lambda m: f"{m['n_eligible']:,}"),
        ("events", 6, lambda m: f"{m['events']:,}"),
        ("inc%", 6, lambda m: f"{m['incidence_pct']:.2f}"),
        ("C (95% CI)", 19, c_with_interval),
        ("pairs", 11, lambda m: f"{m['n_pairs']:,}"),
    ])
    summary = mean_cindex(results)
    landmarks = cohort.landmark_summary()
    print(f"mean C-index: {summary}\nlandmark ages: {landmarks}")

    out_json = runs_dir / "cindex_results.json"
    out_json.write_text(json.dumps({
        "run_dir": str(runs_dir),
        "final_model": str(final),
        "landmark_age_min_years": LANDMARK_AGE_MIN_DAYS / 365.25,
        "landmark_age_max_years": LANDMARK_AGE_MAX_DAYS / 365.25,
        "horizon_years": HORIZON_YEARS,
        "max_gap_years": MAX_GAP_DAYS / 365.25,
        "min_pre_landmark_history_days": MIN_PRE_LANDMARK_HISTORY_DAYS,
        "min_events_for_summary": MIN_EVENTS_FOR_C_SUMMARY,
        "landmark_summary": landmarks,
        "n_subjects_eligible": len(cohort.subjects),
        "phenotype_info": {disease.name: disease.info for disease in cohort.diseases},
        "results": results,
        "summary": summary,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }, indent=2))
    out_npz = runs_dir / "cindex_arrays.npz"
    np.savez_compressed(
        out_npz,
        disease_names=np.asarray([disease.name for disease in cohort.diseases]),
        risks=risks,
        time_to_event=cohort.time_to_event,
        observed=cohort.observed,
        prior_case=cohort.prior_case,
        at_risk=cohort.at_risk,
        landmark_age_days=np.asarray([s.landmark_age_days for s in cohort.subjects], dtype=np.float64),
    )
    print(f"wrote {out_json} and {out_npz}")


if __name__ == "__main__":
    main()
