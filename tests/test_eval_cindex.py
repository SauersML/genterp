"""Tests for the eval_cindex pieces that don't need an AoU cohort."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from genterp.data import AtomVocab, EventStore
from genterp.eval_cindex import (
    CindexCohort,
    Disease,
    LandmarkDataset,
    SubjectIndex,
    _at_risk,
    _build_outcome_table,
    _build_subject_index,
    cindex_by_disease,
    load_diseases,
)

YEAR = 365.25


def _write_etl_cache(
    etl_dir: Path,
    concepts: dict[int, str],
    coverage: dict[int, int],
    ancestors: dict[int, list[int]],
    listed: list[str],
) -> None:
    """Write the ETL cache files that eval_cindex reads."""
    cache_dir = etl_dir / "cache" / "fake-cdr"
    cache_dir.mkdir(parents=True)
    (cache_dir / "concept_codes.json").write_text(json.dumps(
        [[cid, code, "Condition", "Clinical Finding", "S", code.lower()] for cid, code in concepts.items()]
    ))
    (cache_dir / "coverage_and_ancestors-deadbeef.json").write_text(json.dumps({
        "coverage": list(coverage.items()),
        "ancestors": [[cid, [[ancestor, 1] for ancestor in ancestors.get(cid, [])]] for cid in concepts],
    }))
    (cache_dir / "ohdsi_disease_phenotypes.json").write_text(json.dumps(
        [{"concept_code": code, "concept_name": f"Disease {code}"} for code in listed]
    ))


def test_the_most_common_listed_diseases_are_used(tmp_path: Path):
    concepts = {cid: f"SNOMED/{cid}" for cid in range(1, 101)}
    # 1 is the most common concept but no listed disease, and 999 is not in the cohort.
    _write_etl_cache(
        tmp_path, concepts, {cid: 1000 - cid for cid in concepts}, {},
        listed=["SNOMED/999", *(f"SNOMED/{cid}" for cid in range(100, 1, -1))],
    )
    vocab = AtomVocab({code: cid for cid, code in concepts.items()})

    diseases = load_diseases(tmp_path, vocab, top_n=5)

    assert [d.name for d in diseases] == [f"Disease SNOMED/{cid}" for cid in range(2, 7)]
    assert [d.atoms for d in diseases] == [{cid} for cid in range(2, 7)]
    assert len(load_diseases(tmp_path, vocab)) == 50


def test_a_missing_etl_cache_is_an_error_that_training_can_catch(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="aou_etl"):
        load_diseases(tmp_path, AtomVocab({}))


def _events(atoms: list[int], time_seconds: list[int], roles: list[int] | None = None) -> EventStore:
    return EventStore(
        time_seconds=pa.chunked_array([time_seconds]),
        atom=pa.chunked_array([atoms]),
        value=pa.chunked_array([[float("nan")] * len(atoms)]),
        role=pa.chunked_array([roles or [0] * len(atoms)]),
    )


def _subject(subject_id: int, start: int, end: int, landmark_years: float = 40.0) -> SubjectIndex:
    return SubjectIndex(
        subject_id=subject_id,
        start=start,
        end=end,
        birth_seconds=0.0,
        sex=0,
        landmark_age_days=landmark_years * YEAR,
        gap_to_landmark_days=1.0,
        censor_age_days=60 * YEAR,
    )


def test_landmark_dataset_uses_role_for_static_split():
    events = _events(
        atoms=[11, 22, 33],
        time_seconds=[0, 86400, 2 * 86400],
        roles=[0, 10, 0],
    )

    item = LandmarkDataset(events, [_subject(0, 0, 2)], max_events=16)[0]

    assert item["static_atoms"] == [22]
    assert item["event_atoms"] == [11, 33]


def test_outcome_table():
    a, b = 10, 20
    rows = [
        # Had A before the landmark at 40, so the later ones do not count.
        (a, 30.0), (a, 50.0), (a, 50.2),
        # Had B before, and A only once after.
        (b, 35.0), (a, 45.0),
        # The second B comes too soon after the first, the third confirms it.
        (b, 45.0), (b, 45.05), (b, 45.2),
        # Confirmed only after the horizon of ten years.
        (a, 49.99), (a, 50.5),
    ]
    events = _events([atom for atom, _ in rows], [int(age * YEAR * 86400) for _, age in rows])
    subjects = [_subject(0, 0, 2), _subject(1, 3, 4), _subject(2, 5, 7), _subject(3, 8, 9)]

    time_to_event, observed, prior_case = _build_outcome_table(
        events, subjects, [Disease("A", {a}, {}), Disease("B", {b}, {})], n_atoms=64
    )

    assert prior_case.tolist() == [[True, False], [False, True], [False, False], [False, False]]
    assert observed.tolist() == [[False, False], [False, False], [False, True], [False, False]]
    expected = np.full((4, 2), 10 * YEAR)
    expected[2, 1] = 5.2 * YEAR
    np.testing.assert_allclose(time_to_event, expected, rtol=1e-6)


def test_a_disease_of_one_sex_is_scored_in_that_sex():
    sex = np.repeat([0, 1, 2], [1000, 1000, 10])
    has_it = np.zeros((sex.size, 4), dtype=bool)
    has_it[:200, 0] = True  # women, and one man
    has_it[1000, 0] = True
    has_it[1000:1200, 1] = True  # men only
    has_it[:200, 2] = has_it[1000:1020, 2] = True  # ten times as common in women
    has_it[:20, 3] = True  # women only, but too few to tell
    prior_case = has_it & (np.arange(sex.size) % 2 == 0)[:, None]

    at_risk = _at_risk(sex, has_it & ~prior_case, prior_case)

    assert not (at_risk & prior_case).any()
    scored = [[bool(at_risk[sex == code, d].any()) for code in (0, 1, 2)] for d in range(4)]
    assert scored == [[True, False, False], [False, True, False], [True] * 3, [True] * 3]
    assert at_risk[:, 0].sum() == 900


def test_cindex_counts_only_events_within_each_horizon():
    years = np.array([1.0, 2.0, 6.0, 10.0, 0.5])
    risks = np.array([5.0, 4.0, 3.0, 1.0, 0.0])
    cohort = CindexCohort(
        subjects=[], diseases=[Disease("A", {1}, {})], dataset=None, loader=None,  # type: ignore[arg-type]
        time_to_event=(years * YEAR)[:, None],
        observed=np.array([[True], [True], [True], [False], [True]]),
        prior_case=np.array([[False], [False], [False], [False], [True]]),
        at_risk=np.array([[True], [True], [True], [True], [False]]),
    )

    result = cindex_by_disease(cohort, np.stack([risks, -risks], axis=1)[:, :, None], (3.0, 10.0))["A"]

    assert (result["n_eligible"], result["prior_cases"]) == (4, 1)
    assert [(row["events"], row["c_index"]) for row in result["per_horizon"]] == [(2, 1.0), (3, 0.0)]
    assert (result["events"], result["c_index"], result["incidence_pct"]) == (3, 0.0, 75.0)


def test_atoms_shared_with_unrelated_codes_are_not_disease_atoms(tmp_path: Path):
    """A rare subtype that collapsed into a broad ancestor must not make every
    diagnosis under that ancestor count as the disease."""
    _write_etl_cache(
        tmp_path,
        concepts={1: "S/disease", 2: "S/subtype", 3: "S/rare", 4: "S/unrelated"},
        coverage={},
        ancestors={2: [1], 3: [1]},
        listed=["S/disease"],
    )
    vocab = AtomVocab({"S/disease": 1, "S/subtype": 2, "S/rare": 7, "S/unrelated": 7})

    [disease] = load_diseases(tmp_path, vocab)

    assert disease.atoms == {1, 2}
    assert disease.info["n_mixed_atoms_excluded"] == 1


def test_history_and_gap_ignore_demographic_and_unmapped_rows(tmp_path: Path):
    day, year = 86400, int(365.25 * 86400)
    events = pl.DataFrame(
        {
            "subject_id": [1, 1, 1, 1, 2, 2, 2],
            #            race  event    event            unmapped   race  event          event
            "time_seconds": [0, 45 * year, 49 * year, 50 * year - day, 0, 50 * year - 10 * day, 55 * year],
            "atom": [9, 1, 2, 0, 9, 1, 2],
            "value": [None] * 7,
            "role": [10, 0, 0, 0, 10, 0, 0],
        },
        schema_overrides={"value": pl.Float64},
    )
    events.write_parquet(tmp_path / "events.parquet")
    pl.DataFrame(
        {
            "subject_id": [1, 2],
            "start": [0, 4],
            "end": [3, 6],
            "sex": [0, 1],
            "birth_seconds": [0, 0],
            "censor_seconds": [60 * year, 60 * year],
            "split": ["test", "test"],
        }
    ).write_parquet(tmp_path / "subjects.parquet")

    subjects = _build_subject_index(EventStore.from_parquet(tmp_path / "events.parquet"), tmp_path)

    # Subject 2 has ten days of history before the landmark at 50, not 50 years.
    assert [s.subject_id for s in subjects] == [1]
    # The gap runs from the last event the model sees, not the unmapped row.
    np.testing.assert_allclose(subjects[0].gap_to_landmark_days, 365.25)
