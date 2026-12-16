"""Cohort timelines from OMOP-derived Parquet shards (no MEDS layer)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from genterp.progress import ProgressLogger

PAD_ATOM = 0
WindowPolicy = Literal["last", "random", "mixed"]
# "last" takes the most recent max_events, "random" a run of that length from
# anywhere, "mixed" either of the two. Shorter records are kept whole.

# As in scripts/aou_etl.py, which would bring in the BigQuery client.
ROLE_UNKNOWN = 255  # sentinel for events.parquet predating the role column
ROLE_DEATH = 9
ROLE_DEMOGRAPHIC_RACE = 10
ROLE_DEMOGRAPHIC_ETHNICITY = 11
STATIC_ROLES = frozenset({ROLE_DEMOGRAPHIC_RACE, ROLE_DEMOGRAPHIC_ETHNICITY})


def split_static_and_events(
    atoms: np.ndarray, times: np.ndarray, roles: np.ndarray, birth_seconds: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(static_idx, event_idx, age_days)`` for one subject's rows.

    The single definition of "what is an event", shared by training, mark
    counts and the landmark evals. PAD atoms, rows before birth, and rows
    after the day of death are not events. Files that predate the role column
    use the legacy rule: anything in the first half day of life is static.
    """
    age_days = (times - float(birth_seconds)) / 86400.0
    if roles.size and bool((roles == ROLE_UNKNOWN).all()):
        is_static = age_days <= 0.5
    else:
        is_static = np.isin(roles, list(STATIC_ROLES))
    real = atoms != PAD_ATOM
    is_event = ~is_static & real & (age_days >= 0.0)
    death_times = times[roles == ROLE_DEATH]
    if death_times.size:
        is_event &= times < int(death_times.min()) + 86400
    return np.flatnonzero(is_static & real), np.flatnonzero(is_event), age_days


def _derive_event_groups(times: np.ndarray) -> np.ndarray:
    """Dense per-subject group index: contiguous identical timestamps share an id.

    The bag loss treats atoms of one timestamp as a set, not a sequence.
    """
    if times.size == 0:
        return np.zeros(0, dtype=np.int32)
    diff = np.concatenate(([0], (np.diff(times) != 0).astype(np.int32)))
    return np.cumsum(diff, dtype=np.int32)


def _assert_arrow_integer_range(array: pa.ChunkedArray, *, name: str, min_value: int, max_value: int) -> None:
    bounds = pc.min_max(array).as_py()
    observed_min = bounds["min"]
    observed_max = bounds["max"]
    if observed_min is None or observed_max is None:
        return
    if observed_min < min_value or observed_max > max_value:
        raise OverflowError(
            f"{name} cannot be compacted safely: observed range "
            f"[{observed_min}, {observed_max}] exceeds [{min_value}, {max_value}]"
        )


def _select_window(
    event_idx: np.ndarray,
    *,
    max_events: int,
    policy: WindowPolicy,
    mixed_tail_weight: float = 0.5,
) -> np.ndarray:
    if event_idx.size <= max_events:
        return event_idx
    tail = policy == "last" or (policy == "mixed" and np.random.random() < mixed_tail_weight)
    if tail:
        return event_idx[-max_events:]
    max_start = event_idx.size - max_events
    start = int(np.random.randint(0, max_start + 1))
    return event_idx[start : start + max_events]


def _shuffle_same_time(event_idx: np.ndarray, times: np.ndarray) -> np.ndarray:
    if event_idx.size <= 1:
        return event_idx
    out = event_idx.copy()
    window_times = times[out]
    boundaries = np.flatnonzero(window_times[1:] != window_times[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [out.size]))
    for start, stop in zip(starts, stops, strict=True):
        if stop - start > 1:
            out[start:stop] = np.random.permutation(out[start:stop])
    return out


def _drop_events(event_idx: np.ndarray, times: np.ndarray, *, drop_prob: float) -> np.ndarray:
    """Randomly thin same-time atom sets, never emptying a timestamp.

    Dropping every atom at a timestamp would merge two gaps into one that the
    subject never had, which is a false target for the time density.
    """
    if drop_prob <= 0.0 or event_idx.size <= 1:
        return event_idx
    keep = np.random.random(event_idx.size) >= drop_prob
    group = np.unique(times[event_idx], return_inverse=True)[1]
    emptied = np.bincount(group, weights=keep) == 0
    return event_idx[keep | emptied[group]]


@dataclass
class AtomVocab:
    """MEDS-style 'VOCAB/CODE' string -> atom index. Index 0 reserved for PAD.

    Many codes share an atom, an ancestor concept that covers them. The length is
    the number of atoms, which sizes the model's tables, not the number of codes.
    """

    code_to_atom: dict[str, int]

    def __len__(self) -> int:
        if not self.code_to_atom:
            return 1  # PAD only
        return max(self.code_to_atom.values()) + 1

    def encode(self, code: str) -> int:
        return self.code_to_atom.get(code, PAD_ATOM)


@dataclass
class EventStore:
    """Decompressed events.parquet columns, intended to be loaded *once* and shared.

    One decompressed copy of a full cohort takes many GB, even with
    ``memory_map=True``, so every ``CohortDataset`` should get the same store.
    """

    time_seconds: pa.ChunkedArray
    atom: pa.ChunkedArray
    value: pa.ChunkedArray
    role: pa.ChunkedArray

    @property
    def num_rows(self) -> int:
        return int(self.atom.length())

    @classmethod
    def from_parquet(cls, path: str | Path) -> EventStore:
        """Read one column at a time and compact it, so that memory peaks at one wide column.

        Seconds in int32 reach 68 years around 1970, uint16 holds 65k atoms, and
        float32 has more digits than a lab value.
        """
        logger = ProgressLogger("event_store")
        pf = pq.ParquetFile(str(path), memory_map=True)

        def column(name: str, dtype: pa.DataType, bounds: np.iinfo) -> pa.ChunkedArray:
            wide = pf.read(columns=[name]).column(name)
            _assert_arrow_integer_range(wide, name=name, min_value=bounds.min, max_value=bounds.max)
            return wide.cast(dtype)

        time_seconds = column("time_seconds", pa.int32(), np.iinfo(np.int32))
        atom = column("atom", pa.uint16(), np.iinfo(np.uint16))
        value = pf.read(columns=["value"]).column("value").cast(pa.float32())
        if "role" in pf.schema_arrow.names:
            role = column("role", pa.uint8(), np.iinfo(np.uint8))
        else:
            # Files from before the role column stay usable without a new ETL run.
            role = pa.chunked_array([pa.array(np.full(len(atom), ROLE_UNKNOWN, dtype=np.uint8))])
        logger.log("events loaded", f"path={path} rows={len(atom):,}")
        return cls(time_seconds=time_seconds, atom=atom, value=value, role=role)


class CohortDataset(Dataset):
    """events.parquet sorted by (subject_id, time_seconds, atom); subjects.parquet holds per-subject row offsets, sex, birth.

    ``split`` filters subjects.parquet by the ETL-assigned split column (e.g. "train", "test").
    The shared events.parquet is unchanged — splits just expose different subject row-ranges.

    Pass ``events`` (an :class:`EventStore` already loaded by the caller) to skip
    re-reading the parquet — essential when constructing multiple datasets in
    the same process (train + eval).
    """

    def __init__(
        self,
        data_dir: str | Path,
        max_events: int = 4096,
        split: str | None = None,
        events: EventStore | None = None,
        window_policy: WindowPolicy = "last",
        mixed_tail_weight: float = 0.5,
        max_windows_per_subject: int = 1,
        same_time_shuffle: bool = False,
        event_drop_prob: float = 0.0,
        temporal_ood: bool | None = None,
    ):
        if window_policy not in ("last", "random", "mixed"):
            raise ValueError("window_policy must be 'last', 'random', or 'mixed'")
        if not 0.0 <= mixed_tail_weight <= 1.0:
            raise ValueError("mixed_tail_weight must be between 0 and 1")
        if max_windows_per_subject < 1:
            raise ValueError("max_windows_per_subject must be >= 1")
        if not 0.0 <= event_drop_prob < 1.0:
            raise ValueError("event_drop_prob must be in [0, 1)")
        data_dir = Path(data_dir)
        logger = ProgressLogger(f"cohort_dataset:{split or 'all'}")
        if events is None:
            events = EventStore.from_parquet(data_dir / "events.parquet")
        self.event_times = events.time_seconds
        self.event_atoms = events.atom
        self.event_values = events.value
        self.event_roles = events.role

        subjects = pl.read_parquet(data_dir / "subjects.parquet").sort("subject_id")

        if split is not None:
            if "split" not in subjects.columns:
                raise ValueError(
                    f"subjects.parquet has no 'split' column; rerun aou_etl to materialize it (requested split={split!r})"
                )
            subjects = subjects.filter(pl.col("split") == split)
            if subjects.height == 0:
                # Older files have no validation split. The rule that assigns splits
                # takes it out of the old train split and leaves the rest as it was.
                from scripts.aou_etl import split_for_subject as _split_for_subject  # noqa: PLC0415
                full_subjects = pl.read_parquet(data_dir / "subjects.parquet").sort("subject_id")
                derived = (
                    full_subjects
                    .with_columns(
                        pl.col("subject_id").map_elements(_split_for_subject, return_dtype=pl.Utf8).alias("_derived_split")
                    )
                    .filter(pl.col("_derived_split") == split)
                    .drop("_derived_split")
                )
                if derived.height == 0:
                    raise ValueError(f"no subjects in split={split!r}")
                subjects = derived
                logger.log(
                    "fallback: derived split from subject_id (legacy subjects.parquet)",
                    f"derived_subjects={subjects.height:,}",
                )
        if temporal_ood is not None:
            if "temporal_ood" not in subjects.columns:
                raise ValueError(
                    "subjects.parquet has no 'temporal_ood' column; rerun aou_etl to materialize it"
                )
            subjects = subjects.filter(pl.col("temporal_ood") == bool(temporal_ood))
            if subjects.height == 0:
                raise ValueError(f"no subjects with temporal_ood={temporal_ood} in split={split!r}")

        self.split = split
        self.start = subjects["start"].to_numpy()
        self.end = subjects["end"].to_numpy()
        self.sex = subjects["sex"].to_numpy()
        self.birth_seconds = subjects["birth_seconds"].to_numpy()
        self.censor_seconds = subjects["censor_seconds"].to_numpy()

        self.max_events = max_events
        self.window_policy = window_policy
        self.mixed_tail_weight = float(mixed_tail_weight)
        self.same_time_shuffle = bool(same_time_shuffle)
        self.event_drop_prob = float(event_drop_prob)
        physical_rows = np.maximum(self.end - self.start + 1, 1)
        physical_lengths = np.minimum(physical_rows, max_events).astype(np.int64)
        if window_policy in ("random", "mixed") and max_windows_per_subject > 1:
            repeats = np.ceil(physical_rows / max_events).astype(np.int64)
            repeats = np.clip(repeats, 1, max_windows_per_subject)
        else:
            repeats = np.ones(len(self.start), dtype=np.int64)
        self.subject_indices = np.repeat(np.arange(len(self.start), dtype=np.int64), repeats)
        self.lengths = physical_lengths[self.subject_indices].astype(np.int64).tolist()
        mean_length = float(np.mean(self.lengths)) if self.lengths else 0.0
        logger.log(
            "dataset ready",
            f"subjects={len(self.start):,} samples={len(self.lengths):,} mean_length={mean_length:.1f} "
            f"window_policy={window_policy} max_windows_per_subject={max_windows_per_subject}",
        )

    def __len__(self) -> int:
        return int(self.subject_indices.shape[0])

    def atom_counts(self, n_atoms: int) -> np.ndarray:
        """Atom counts over the materialized subject split.

        Windows are not cut here, since random ones can show any event in time.
        """
        counts = np.zeros(n_atoms, dtype=np.float64)
        for start, end, birth in zip(self.start, self.end, self.birth_seconds, strict=True):
            length = int(end) + 1 - int(start)
            if length <= 0:
                continue
            atoms = self.event_atoms.slice(int(start), length).to_numpy()
            times = self.event_times.slice(int(start), length).to_numpy()
            roles = self.event_roles.slice(int(start), length).to_numpy()
            event_atoms = atoms[split_static_and_events(atoms, times, roles, birth)[1]]
            if event_atoms.size:
                counts += np.bincount(event_atoms, minlength=n_atoms)[:n_atoms]
        counts[PAD_ATOM] = 0.0
        if counts.sum() <= 0:
            raise ValueError("events.parquet has no non-PAD atoms")
        return counts.astype(np.float32, copy=False)

    def __getitem__(self, idx: int) -> dict:
        idx = int(self.subject_indices[idx])
        s, e = int(self.start[idx]), int(self.end[idx])
        length = e + 1 - s
        birth = float(self.birth_seconds[idx])
        max_events = self.max_events

        atoms = self.event_atoms.slice(s, length).to_numpy()
        times = self.event_times.slice(s, length).to_numpy()
        values = self.event_values.slice(s, length).to_numpy()
        roles = self.event_roles.slice(s, length).to_numpy()
        static_idx, event_idx_all, delta_days = split_static_and_events(atoms, times, roles, birth)
        event_idx = _select_window(
            event_idx_all,
            max_events=max_events,
            policy=self.window_policy,
            mixed_tail_weight=self.mixed_tail_weight,
        )
        ends_mid_record = event_idx.size > 0 and event_idx[-1] != event_idx_all[-1]
        if self.same_time_shuffle:
            event_idx = _shuffle_same_time(event_idx, times)
        event_idx = _drop_events(event_idx, times, drop_prob=self.event_drop_prob)

        # A window that stops mid-record is not censored at the end of
        # observation: more events follow it. NaN tells the loss to leave the
        # survival term out instead of claiming an event-free remainder.
        censor_age_days = float("nan") if ends_mid_record else (float(self.censor_seconds[idx]) - birth) / 86400.0
        return {
            "sex": int(self.sex[idx]),
            "static_atoms": atoms[static_idx].tolist(),
            "event_atoms": atoms[event_idx].tolist(),
            "event_ages": delta_days[event_idx].astype(np.float32, copy=False),
            "event_values": values[event_idx].astype(np.float32, copy=False),
            # Over the window, so that they count up from 0 without gaps.
            "event_groups": _derive_event_groups(times[event_idx]),
            "censor_age_days": float(censor_age_days),
            "length": int(event_idx.size),
        }


def _pad_size(size: int, pad_to_multiple_of: int | None) -> int:
    if pad_to_multiple_of is None:
        return size
    if pad_to_multiple_of <= 0:
        raise ValueError("pad_to_multiple_of must be > 0")
    return ((size + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of


def _pad_atoms(
    seqs: list[list[int]],
    *,
    pad_to_multiple_of: int | None = None,
    min_size: int = 1,
) -> torch.Tensor:
    """Pad per-subject atom sequences. Always emits S >= min_size."""
    B = len(seqs)
    S = max((len(seq) for seq in seqs), default=0)
    S = _pad_size(max(S, min_size), pad_to_multiple_of)
    out = torch.full((B, S), PAD_ATOM, dtype=torch.long)
    for i, seq in enumerate(seqs):
        if seq:
            out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


def collate(batch: list[dict], *, pad_to_multiple_of: int | None = None) -> dict:
    B = len(batch)
    static_atoms = _pad_atoms([b["static_atoms"] for b in batch], pad_to_multiple_of=pad_to_multiple_of)
    # The step from the last event to the end of observation needs a free slot.
    event_seqs = [b["event_atoms"] for b in batch]
    n_ev_max = max((len(seq) for seq in event_seqs), default=0)
    event_atoms = _pad_atoms(
        event_seqs,
        pad_to_multiple_of=pad_to_multiple_of,
        min_size=n_ev_max + 1,
    )
    M, T = static_atoms.shape[1], event_atoms.shape[1]

    static_pad = torch.ones(B, M, dtype=torch.bool)
    event_pad = torch.ones(B, T, dtype=torch.bool)
    event_ages = torch.zeros(B, T, dtype=torch.float32)
    event_values = torch.full((B, T), float("nan"), dtype=torch.float32)
    target_atoms = torch.zeros(B, T, dtype=torch.long)
    event_groups = torch.full((B, T), -1, dtype=torch.long)  # -1 is no group, 0 is one
    for i, b in enumerate(batch):
        static_pad[i, : len(b["static_atoms"])] = False
        n_ev = len(b["event_atoms"])
        event_pad[i, :n_ev] = False
        if n_ev:
            groups = b.get("event_groups")
            if groups is not None and len(groups):
                event_groups[i, :n_ev] = torch.from_numpy(np.asarray(groups, dtype=np.int64))
            event_ages[i, :n_ev] = torch.from_numpy(b["event_ages"])
            event_values[i, :n_ev] = torch.from_numpy(b["event_values"])
            target_atoms[i, :n_ev] = event_atoms[i, :n_ev]
    static_pad[:, 0] = False

    out = {
        "static_atoms": static_atoms,
        "static_pad": static_pad,
        "event_atoms": event_atoms,
        "event_pad": event_pad,
        "event_ages": event_ages,
        "event_values": event_values,
        "event_groups": event_groups,
        "target_atoms": target_atoms,
        "censor_age": torch.tensor([b["censor_age_days"] for b in batch], dtype=torch.float32),
        "sex": torch.tensor([b["sex"] for b in batch], dtype=torch.long),
        "length": torch.tensor([b.get("length", len(b["event_atoms"])) for b in batch], dtype=torch.long),
    }
    if all("landmark_age_days" in b for b in batch):
        out["landmark_age"] = torch.tensor([b["landmark_age_days"] for b in batch], dtype=torch.float32)
    return out
