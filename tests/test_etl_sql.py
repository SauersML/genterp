from __future__ import annotations

import duckdb
import polars as pl

from scripts import aou_etl
from scripts.aou_etl import (
    EVENT_CACHE_SCHEMA,
    _cache_key,
    _coverage_sql,
    _drug_events_sql,
    _observation_string_value_counts_sql,
    _own_counts_sql,
    _sex_sql,
    split_for_subject,
)


def test_drug_event_counts_and_coverage_use_ingredient_concepts():
    cdr = "project.dataset"

    for sql in (_drug_events_sql(cdr), _coverage_sql(cdr), _own_counts_sql(cdr)):
        assert "drug_strength" in sql
        assert "ingredient_concept_id AS cid" in sql
        assert "drug_concept_id AS cid" not in sql


def test_observation_string_counts_require_event_timestamp():
    sql = _observation_string_value_counts_sql("project.dataset")

    assert "o.observation_datetime IS NOT NULL" in sql
    assert "LOWER(o.value_as_string)" in sql
    assert "LENGTH(n.normalized_value) <= 64" in sql
    assert "REGEXP_CONTAINS(n.normalized_value, r'@')" in sql
    assert "REGEXP_CONTAINS(n.normalized_value, r'\\d{7,}')" in sql


def test_event_cache_key_includes_role_schema_version():
    key = _cache_key("project.dataset")

    assert EVENT_CACHE_SCHEMA in key
    assert "values-v5" not in key


def test_sex_uses_the_concepts_the_person_table_actually_contains():
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT {_sex_sql()} FROM (VALUES (45880669), (8507), (45878463), (8532), (903096), (NULL)) "
        "AS person(sex_at_birth_concept_id)"
    ).fetchall()

    assert [r[0] for r in rows] == [1, 1, 0, 0, 2, 2]


def test_tiny_mode_samples_every_vocabulary_source(monkeypatch):
    """Counting some sources on everyone would keep atoms the 10% cohort barely has."""
    for tiny, expected in ((False, 0), (True, 11)):
        monkeypatch.setattr(aou_etl, "TINY", tiny)
        for sql in (_coverage_sql("p.d"), _own_counts_sql("p.d")):
            assert sql.count("MOD(") == expected


def test_value_stats_are_per_atom_in_native_units_and_train_only(tmp_path, monkeypatch):
    monkeypatch.setattr(aou_etl, "THRESHOLD", 3)
    train = [s for s in range(200) if split_for_subject(s) == "train"][:5]
    held_out = next(s for s in range(200) if split_for_subject(s) == "test")
    rows = [(s, "A", 1.0 + 0.01 * i) for i, s in enumerate(train)]
    rows += [(s, "A_child", 1.0 - 0.01 * i) for i, s in enumerate(train)]
    rows += [(s, "B", 900.0) for s in train]
    rows += [(held_out, "A", 1e6)]
    subject_id, code, value = zip(*rows, strict=True)
    events = tmp_path / "all_events.parquet"
    pl.DataFrame({"subject_id": subject_id, "code": code, "value": value}).write_parquet(events)

    stats = aou_etl._cached_value_stats(events, {"A": 1, "A_child": 1, "B": 2}, tmp_path, "src", "vocab")

    assert set(stats) == {"A", "B"}
    assert abs(stats["A"]["mu"] - 1.0) < 1e-9
    assert 0.01 < stats["A"]["sigma"] < 0.05
    assert stats["B"] == {"mu": 900.0, "sigma": 1.0}
