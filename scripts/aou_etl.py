"""Build genterp's training data from the All of Us OMOP tables.

Writes the files that README.md describes to ~/genterp/etl:

  - Drugs become their RxNorm ingredients.
  - A code that fewer than ``THRESHOLD`` people have collapses into an ancestor.
  - The answers to survey questions are events too, also those given as text.
  - Follow-up ends with the observation period, or with death if that is earlier.

What BigQuery returns is kept in ~/genterp/etl/cache, so another run is cheap.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import duckdb
import polars as pl
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from google.cloud import bigquery, storage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genterp.progress import ProgressLogger, install_crash_diagnostics
from genterp.vocab import (
    ROLE_CONDITION,
    ROLE_DEATH,
    ROLE_DEMOGRAPHIC_ETHNICITY,
    ROLE_DEMOGRAPHIC_RACE,
    ROLE_DEVICE,
    ROLE_DRUG_INGREDIENT,
    ROLE_MEASUREMENT,
    ROLE_OBSERVATION_ANSWER,
    ROLE_OBSERVATION_QUESTION,
    ROLE_OBSERVATION_STRING,
    ROLE_PROCEDURE,
    ROLE_VISIT,
    build_atom_registry,
    collapse_targets,
    materialize_atom_indices,
)

THRESHOLD = 500
TEST_SPLIT_PERCENT = 20
VALIDATION_SPLIT_PERCENT = 10
TINY_PERSON_MOD = 10  # --tiny samples 1 in N person_ids end-to-end
TINY = False  # set by main() from --tiny; module-level so SQL builders read it
EVENT_CACHE_SCHEMA = "values-v4"
FINAL_EVENTS_SHARDS = 128
CONCEPT_CHUNK = 100_000  # a BigQuery request can hold about 10 MB, and so can its parameters
DEATH_CONCEPT_ID = 4306655  # OMOP standard concept for Death (SNOMED 419620001).
OHDSI_LIBRARY_URL = "https://github.com/OHDSI/PhenotypeLibrary/archive/refs/heads/main.zip"
SNOMED_DISEASE_CODE = "64572001"  # SNOMED 'Disease (disorder)'

NON_DRUG_TABLES = [
    ("condition_occurrence", "condition_concept_id", "condition_start_datetime", ROLE_CONDITION),
    ("procedure_occurrence", "procedure_concept_id", "procedure_datetime", ROLE_PROCEDURE),
    ("visit_occurrence", "visit_concept_id", "visit_start_datetime", ROLE_VISIT),
    ("device_exposure", "device_concept_id", "device_exposure_start_datetime", ROLE_DEVICE),
]

_LOGGER = ProgressLogger("aou_etl")


def _log(msg: str) -> None:
    _LOGGER.log(f"{msg} [RSS={psutil.Process().memory_info().rss / 1e9:.2f}GB]")


class BigQuery:
    """One OMOP dataset. The client is made when it is first needed."""

    def __init__(self, cdr: str):
        self.cdr = cdr

    @functools.cached_property
    def client(self) -> bigquery.Client:
        return bigquery.Client()

    def _run(self, sql: str, label: str, **arrays: list[int]) -> bigquery.QueryJob:
        parameters = [bigquery.ArrayQueryParameter(name, "INT64", values) for name, values in arrays.items()]
        job = self.client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=parameters))
        _log(f"query {label}: job_id={job.job_id}")
        started = time.monotonic()
        while not job.done():
            units = job.timeline[-1] if job.timeline else None
            progress = f"{units.completed_units} units done, {units.pending_units} to do" if units else job.state
            _log(f"query {label}: {progress} after {time.monotonic() - started:.0f}s")
            time.sleep(5)
        if job.error_result:
            raise RuntimeError(f"query {label} failed: {job.error_result}")
        return job

    def query(self, sql: str, label: str, **arrays: list[int]) -> pa.Table:
        """The result of a query. ``arrays`` are its INT64 array parameters."""
        table = self._run(sql, label, **arrays).to_arrow()
        _log(f"query {label}: {table.num_rows:,} rows")
        return table

    def export(self, sql: str, label: str, out_path: Path) -> None:
        """Write a result to a local Parquet file, by way of the workspace bucket.

        The events are too many for a normal result (``responseTooLarge``), and All of
        Us accounts cannot make a dataset to put a table in.
        """
        workspace_bucket = os.environ.get("WORKSPACE_BUCKET", "")
        if not workspace_bucket.startswith("gs://"):
            raise RuntimeError(f"WORKSPACE_BUCKET is {workspace_bucket!r}, not a gs:// address")
        bucket, _, base = workspace_bucket.removeprefix("gs://").partition("/")
        prefix = f"{base.rstrip('/')}/genterp/etl/bq_exports/{label}-{time.time_ns():x}/".lstrip("/")
        self._run(
            f"EXPORT DATA OPTIONS (uri = 'gs://{bucket}/{prefix}part-*.parquet', format = 'PARQUET') AS\n{sql}",
            f"{label} export",
        )
        blobs = sorted(storage.Client().list_blobs(bucket, prefix=prefix), key=lambda blob: blob.name)
        tmp = out_path.with_suffix(".tmp")
        shard = out_path.with_suffix(".shard.tmp")
        writer: pq.ParquetWriter | None = None
        rows = 0
        for i, blob in enumerate(blobs, start=1):
            blob.download_to_filename(shard)
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=262_144):
                writer = writer or pq.ParquetWriter(tmp, batch.schema, compression="zstd")
                writer.write_batch(batch)
                rows += batch.num_rows
            shard.unlink()
            _log(f"{label}: file {i} of {len(blobs)}, {rows:,} rows")
        if writer is None:
            raise RuntimeError(f"the export of {label} has no rows")
        writer.close()
        tmp.replace(out_path)
        for blob in blobs:
            blob.delete()


def _rows(table: pa.Table) -> Iterator[tuple]:
    return zip(*(column.to_pylist() for column in table.columns), strict=True)


def _tiny_predicate(person_col: str) -> str:
    """SQL that keeps 1 in ``TINY_PERSON_MOD`` people with --tiny. It goes into each table's WHERE, so BigQuery scans less."""
    return f" AND MOD({person_col}, {TINY_PERSON_MOD}) = 0" if TINY else ""


def split_for_subject(subject_id: int) -> str:
    """The split depends on the person_id only, so it survives a new data release."""
    digest = hashlib.sha256(str(int(subject_id)).encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < TEST_SPLIT_PERCENT:
        return "test"
    if bucket < TEST_SPLIT_PERCENT + VALIDATION_SPLIT_PERCENT:
        return "validation"
    return "train"


def _cache_key(cdr: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", cdr).strip("_")
    suffix = f"_tiny{TINY_PERSON_MOD}x" if TINY else ""
    return f"{key}_threshold-{THRESHOLD}_{EVENT_CACHE_SCHEMA}{suffix}"


def _write_json(path: Path, data: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.replace(path)
    _log(f"wrote {path} ({len(data):,} items)")


def _cache_json(path: Path, build: Callable[[], object]) -> object:
    if path.exists():
        _log(f"cached: {path.name}")
    else:
        _write_json(path, build())
    return json.loads(path.read_text())


def _cache_parquet(path: Path, build: Callable[[], pl.DataFrame]) -> pl.DataFrame:
    if path.exists():
        _log(f"cached: {path.name}")
    else:
        tmp = path.with_suffix(".tmp")
        build().write_parquet(tmp)
        tmp.replace(path)
        _log(f"wrote {path}")
    return pl.read_parquet(path)


def _stable_json_fingerprint(data: object) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _path_fingerprint(path: Path) -> str:
    stat = path.stat()
    payload = f"{stat.st_size}:{stat.st_mtime_ns}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _publish(source: Path, dest: Path) -> None:
    """Give a cached file its public name, as a hard link where the file system allows it."""
    dest.unlink(missing_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)
    _log(f"published {dest}")


def _sex_sql() -> str:
    """Sex at birth as 1 = male, 0 = female, 2 = other or not reported.

    AoU codes ``person`` with survey-answer concepts (45880669 / 45878463), not
    the OMOP gender concepts 8507 / 8532. Both pairs are accepted.
    """
    return (
        "CASE WHEN sex_at_birth_concept_id IN (45880669, 8507) THEN 1 "
        "WHEN sex_at_birth_concept_id IN (45878463, 8532) THEN 0 ELSE 2 END"
    )


def _non_drug_events_cte(cdr: str, with_time: bool, with_role: bool = False) -> str:
    """Conditions, procedures, visits and devices. The counts need neither time nor role."""
    cols = "person_id, {c} AS cid"
    if with_time:
        cols += ", {t} AS t"
    if with_role:
        cols += ", {r} AS role"
    where = "{c} > 0 AND {t} IS NOT NULL" if with_time else "{c} > 0"
    tiny = _tiny_predicate("person_id")
    parts = [
        f"SELECT {cols.format(c=col, t=tcol, r=role)} FROM `{cdr}.{tbl}` "
        f"WHERE {where.format(c=col, t=tcol)}{tiny}"
        for tbl, col, tcol, role in NON_DRUG_TABLES
    ]
    return "\n  UNION ALL ".join(parts)


def _drug_ingredient_events_cte(cdr: str, with_time: bool) -> str:
    """Drugs as RxNorm ingredients, for the events and for the counts, so that both see the same concepts."""
    time_col = ", de.drug_exposure_start_datetime AS t" if with_time else ""
    time_filter = " AND de.drug_exposure_start_datetime IS NOT NULL" if with_time else ""
    return f"""
      SELECT de.person_id, ds.ingredient_concept_id AS cid{time_col}
      FROM `{cdr}.drug_exposure` de
      JOIN `{cdr}.drug_strength` ds ON ds.drug_concept_id = de.drug_concept_id
      WHERE de.drug_concept_id > 0
        AND ds.ingredient_concept_id > 0{time_filter}{_tiny_predicate("de.person_id")}
    """


def _text_answers_cte(cdr: str) -> str:
    """Text answers of at most 64 characters, without "@" or seven digits in a row, which could identify someone."""
    return f"""
    WITH normalized AS (
      SELECT
        o.person_id,
        o.observation_datetime,
        o.observation_concept_id,
        TRIM(REGEXP_REPLACE(LOWER(o.value_as_string), r'\\s+', ' ')) AS normalized_value
      FROM `{cdr}.observation` o
      WHERE o.observation_concept_id > 0
        AND o.observation_datetime IS NOT NULL
        AND o.value_as_string IS NOT NULL{_tiny_predicate("o.person_id")}
    ),
    answers AS (
      SELECT
        n.person_id,
        n.observation_datetime,
        CONCAT(c.vocabulary_id, '/', c.concept_code, '=str:', n.normalized_value) AS code
      FROM normalized n
      JOIN `{cdr}.concept` c ON c.concept_id = n.observation_concept_id
      WHERE n.normalized_value != ''
        AND LENGTH(n.normalized_value) <= 64
        AND NOT REGEXP_CONTAINS(n.normalized_value, r'@')
        AND NOT REGEXP_CONTAINS(n.normalized_value, r'\\d{{7,}}')
    )
    """


def _drug_events_sql(cdr: str) -> str:
    return f"""
    WITH drug_ingredient_events AS (
      {_drug_ingredient_events_cte(cdr, with_time=True)}
    )
    SELECT
      CAST(drug_ingredient_events.person_id AS INT64) AS subject_id,
      UNIX_SECONDS(drug_ingredient_events.t) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      drug_ingredient_events.cid AS cid,
      CAST(NULL AS FLOAT64) AS value,
      {ROLE_DRUG_INGREDIENT} AS role
    FROM drug_ingredient_events
    JOIN `{cdr}.concept` c ON c.concept_id = drug_ingredient_events.cid
    """


def _non_drug_events_sql(cdr: str) -> str:
    return f"""
    WITH events AS (
      {_non_drug_events_cte(cdr, with_time=True, with_role=True)}
    )
    SELECT
      CAST(events.person_id AS INT64) AS subject_id,
      UNIX_SECONDS(events.t) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      events.cid AS cid,
      CAST(NULL AS FLOAT64) AS value,
      events.role AS role
    FROM events JOIN `{cdr}.concept` c ON c.concept_id = events.cid
    """


def _measurement_events_sql(cdr: str) -> str:
    return f"""
    SELECT
      CAST(m.person_id AS INT64) AS subject_id,
      UNIX_SECONDS(m.measurement_datetime) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      m.measurement_concept_id AS cid,
      m.value_as_number AS value,
      {ROLE_MEASUREMENT} AS role
    FROM `{cdr}.measurement` m JOIN `{cdr}.concept` c ON c.concept_id = m.measurement_concept_id
    WHERE m.measurement_concept_id > 0 AND m.measurement_datetime IS NOT NULL{_tiny_predicate("m.person_id")}
    """


def _observation_string_value_events_sql(cdr: str) -> str:
    """Answers given as text, such as regions of residence, as codes of the form ``VOCAB/CODE=str:text``.

    The question's own concept says only that it was answered. These codes are no
    OMOP concepts, so they have no ancestors and stay only if enough people have them.
    """
    return f"""{_text_answers_cte(cdr)}
    SELECT
      CAST(person_id AS INT64) AS subject_id,
      UNIX_SECONDS(observation_datetime) AS time_seconds,
      code,
      CAST(NULL AS INT64) AS cid,
      CAST(NULL AS FLOAT64) AS value,
      {ROLE_OBSERVATION_STRING} AS role
    FROM answers
    """


def _observation_string_value_counts_sql(cdr: str) -> str:
    """How many people gave each text answer."""
    return f"""{_text_answers_cte(cdr)}
    SELECT code, COUNT(DISTINCT person_id) AS n
    FROM answers
    GROUP BY code
    """


def _observation_events_sql(cdr: str) -> str:
    """The question, with its numeric answer if there is one, and a categorical answer as a second event."""
    return f"""
    SELECT
      CAST(o.person_id AS INT64) AS subject_id,
      UNIX_SECONDS(o.observation_datetime) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      o.observation_concept_id AS cid,
      CAST(o.value_as_number AS FLOAT64) AS value,
      {ROLE_OBSERVATION_QUESTION} AS role
    FROM `{cdr}.observation` o
    JOIN `{cdr}.concept` c ON c.concept_id = o.observation_concept_id
    WHERE o.observation_concept_id > 0 AND o.observation_datetime IS NOT NULL{_tiny_predicate("o.person_id")}
    UNION ALL
    SELECT
      CAST(o.person_id AS INT64) AS subject_id,
      UNIX_SECONDS(o.observation_datetime) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      o.value_as_concept_id AS cid,
      CAST(NULL AS FLOAT64) AS value,
      {ROLE_OBSERVATION_ANSWER} AS role
    FROM `{cdr}.observation` o
    JOIN `{cdr}.concept` c ON c.concept_id = o.value_as_concept_id
    WHERE o.value_as_concept_id IS NOT NULL AND o.value_as_concept_id > 0
      AND o.observation_datetime IS NOT NULL{_tiny_predicate("o.person_id")}
    """


def _death_events_sql(cdr: str) -> str:
    """One event at the date of death, from the primary death record if one is marked, else the earliest."""
    return f"""
    WITH ranked AS (
      SELECT
        person_id,
        COALESCE(death_date, DATE(death_datetime)) AS death_date,
        ROW_NUMBER() OVER (
          PARTITION BY person_id
          ORDER BY
            IFNULL(primary_death_record, FALSE) DESC,
            COALESCE(death_date, DATE(death_datetime)) ASC
        ) AS row_num
      FROM `{cdr}.aou_death`
      WHERE COALESCE(death_date, DATE(death_datetime)) IS NOT NULL{_tiny_predicate("person_id")}
    )
    SELECT
      CAST(r.person_id AS INT64) AS subject_id,
      UNIX_SECONDS(TIMESTAMP(r.death_date)) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      {DEATH_CONCEPT_ID} AS cid,
      CAST(NULL AS FLOAT64) AS value,
      {ROLE_DEATH} AS role
    FROM ranked r
    JOIN `{cdr}.concept` c ON c.concept_id = {DEATH_CONCEPT_ID}
    WHERE r.row_num = 1
    """


def _demographics_events_sql(cdr: str) -> str:
    """Race and ethnicity as events at birth. Their roles send them to the static prefix."""
    birth_ts = (
        "TIMESTAMP(DATE(p.year_of_birth, "
        "COALESCE(p.month_of_birth, 1), COALESCE(p.day_of_birth, 1)))"
    )
    return f"""
    SELECT
      CAST(p.person_id AS INT64) AS subject_id,
      UNIX_SECONDS({birth_ts}) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      p.race_concept_id AS cid,
      CAST(NULL AS FLOAT64) AS value,
      {ROLE_DEMOGRAPHIC_RACE} AS role
    FROM `{cdr}.person` p
    JOIN `{cdr}.concept` c ON c.concept_id = p.race_concept_id
    WHERE p.race_concept_id > 0{_tiny_predicate("p.person_id")}
    UNION ALL
    SELECT
      CAST(p.person_id AS INT64) AS subject_id,
      UNIX_SECONDS({birth_ts}) AS time_seconds,
      CONCAT(c.vocabulary_id, '/', c.concept_code) AS code,
      p.ethnicity_concept_id AS cid,
      CAST(NULL AS FLOAT64) AS value,
      {ROLE_DEMOGRAPHIC_ETHNICITY} AS role
    FROM `{cdr}.person` p
    JOIN `{cdr}.concept` c ON c.concept_id = p.ethnicity_concept_id
    WHERE p.ethnicity_concept_id > 0{_tiny_predicate("p.person_id")}
    """


def _all_events_sql(cdr: str) -> str:
    """All events, unsorted. Sorting here would leave BigQuery a single worker
    for the last stage, and the export would take hours.
    """
    return f"""
    WITH events AS (
      ({_non_drug_events_sql(cdr)})
      UNION ALL ({_drug_events_sql(cdr)})
      UNION ALL ({_measurement_events_sql(cdr)})
      UNION ALL ({_observation_events_sql(cdr)})
      UNION ALL ({_observation_string_value_events_sql(cdr)})
      UNION ALL ({_death_events_sql(cdr)})
      UNION ALL ({_demographics_events_sql(cdr)})
    )
    SELECT subject_id, time_seconds, code, cid, value, role
    FROM events
    """


def _all_cids_cte(cdr: str) -> str:
    """(person_id, cid) for every source of events that has a concept.

    Both counts use it, so the threshold sees the people whose events are kept.
    """
    tiny = _tiny_predicate("person_id")
    sources = [
        ("measurement", "measurement_concept_id", "measurement_concept_id > 0"),
        ("observation", "observation_concept_id", "observation_concept_id > 0"),
        ("observation", "value_as_concept_id", "value_as_concept_id > 0"),
        ("aou_death", str(DEATH_CONCEPT_ID), "COALESCE(death_date, DATE(death_datetime)) IS NOT NULL"),
        ("person", "race_concept_id", "race_concept_id > 0"),
        ("person", "ethnicity_concept_id", "ethnicity_concept_id > 0"),
    ]
    selects = [
        _non_drug_events_cte(cdr, with_time=False),
        _drug_ingredient_events_cte(cdr, with_time=False),
        *(f"SELECT person_id, {cid} AS cid FROM `{cdr}.{table}` WHERE {where}{tiny}" for table, cid, where in sources),
    ]
    return "\n      UNION ALL ".join(selects)


def _coverage_sql(cdr: str) -> str:
    """For each concept, about how many people have it or a descendant (within 2%).

    Joining the events to their ancestors would give 10 billion rows. Instead each
    concept gets one HyperLogLog sketch of its people, and the sketches are merged.
    """
    return f"""
    WITH events AS (
      {_all_cids_cte(cdr)}
    ),
    cid_sketches AS (
      SELECT cid, HLL_COUNT.INIT(person_id, 12) AS sketch
      FROM events
      GROUP BY cid
    )
    SELECT ca.ancestor_concept_id AS aid,
           HLL_COUNT.MERGE(cid_sketches.sketch) AS n
    FROM cid_sketches
    JOIN `{cdr}.concept_ancestor` ca ON ca.descendant_concept_id = cid_sketches.cid
    GROUP BY ca.ancestor_concept_id
    """


def _ancestor_closure_sql(cdr: str) -> str:
    """All ancestors of the given concepts. ``concept_ancestor`` already holds every pair at any distance."""
    return f"""
    SELECT descendant_concept_id AS d,
           ancestor_concept_id   AS a,
           min_levels_of_separation AS hops
    FROM `{cdr}.concept_ancestor`
    WHERE descendant_concept_id IN UNNEST(@cohort)
      AND min_levels_of_separation > 0
    """


def _own_counts_sql(cdr: str) -> str:
    """How many people have each concept itself. A billion rows are too many to count here without running out of memory."""
    return f"""
    WITH events AS (
      {_all_cids_cte(cdr)}
    )
    SELECT cid, COUNT(DISTINCT person_id) AS n
    FROM events
    GROUP BY cid
    """


def _cached_coverage_and_ancestors(
    bq: BigQuery, cids: list[int], cache_dir: Path
) -> tuple[dict[int, int], dict[int, dict[int, int]]]:
    """Return ``{concept: people}`` and ``{concept: {ancestor: steps}}``."""

    def build() -> dict[str, list]:
        coverage = bq.query(_coverage_sql(bq.cdr), "coverage")
        ancestors: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for cid, ancestor, hops in _rows(bq.query(_ancestor_closure_sql(bq.cdr), "ancestors", cohort=cids)):
            ancestors[cid].append((ancestor, hops))
        return {
            "coverage": sorted(_rows(coverage)),
            "ancestors": [(cid, sorted(pairs)) for cid, pairs in sorted(ancestors.items())],
        }

    key = _stable_json_fingerprint(sorted(cids))
    payload = _cache_json(cache_dir / f"coverage_and_ancestors-{key}.json", build)
    return dict(payload["coverage"]), {cid: dict(pairs) for cid, pairs in payload["ancestors"]}


def _cached_concept_codes(bq: BigQuery, ids: set[int], cache_dir: Path) -> dict[int, str]:
    """Return ``{concept_id: "VOCABULARY/CODE"}`` for at least ``ids``."""
    path = cache_dir / "concept_codes.json"
    codes = {cid: code for cid, code, *_ in json.loads(path.read_text())} if path.exists() else {}
    missing = sorted(ids - codes.keys())
    sql = f"SELECT concept_id, vocabulary_id, concept_code FROM `{bq.cdr}.concept` WHERE concept_id IN UNNEST(@ids)"
    for start in range(0, len(missing), CONCEPT_CHUNK):
        table = bq.query(sql, "concept codes", ids=missing[start : start + CONCEPT_CHUNK])
        codes.update((cid, f"{vocabulary}/{code}") for cid, vocabulary, code in _rows(table))
    if missing:
        _write_json(path, sorted(codes.items()))
    return codes


def _ohdsi_condition_cohorts(library: zipfile.ZipFile) -> dict[int, dict[str, str]]:
    """The diseases of the OHDSI Phenotype Library: ``{root concept: row of Cohorts.csv}``.

    Kept are reference cohorts that start from a diagnosis and whose concept set has
    one concept and no exclusion. If two share a concept, the lower id counts.
    """
    folder = "PhenotypeLibrary-main/inst"
    # The file starts with a byte order mark, which would become part of the first column's name.
    text = library.read(f"{folder}/Cohorts.csv").decode("utf-8-sig")
    reference = {
        int(row["cohortId"]): row
        for row in csv.DictReader(io.StringIO(text, newline=""))
        if row["isReferenceCohort"].strip().lower() in ("1", "1.0", "true", "yes")
    }
    files = set(library.namelist())
    roots: dict[int, dict[str, str]] = {}
    for cohort_id, row in sorted(reference.items()):
        path = f"{folder}/cohorts/{cohort_id}.json"
        if path not in files:
            continue
        cohort = json.loads(library.read(path).decode(errors="replace"))
        starts = cohort.get("PrimaryCriteria", {}).get("CriteriaList", [])
        codeset = next((c["ConditionOccurrence"].get("CodesetId") for c in starts if "ConditionOccurrence" in c), None)
        sets = {s["id"]: s["expression"]["items"] for s in cohort.get("ConceptSets", [])}
        items = sets.get(codeset, [])
        if len(items) == 1 and not items[0].get("isExcluded"):
            roots.setdefault(int(items[0]["concept"]["CONCEPT_ID"]), row)
    _log(f"OHDSI library: {len(reference):,} reference cohorts, {len(roots):,} of them single conditions")
    return roots


def _cached_ohdsi_disease_phenotypes(bq: BigQuery, cache_dir: Path) -> list[dict[str, object]]:
    """The conditions of the OHDSI Phenotype Library that lie under SNOMED's "Disease".

    OMOP's ``concept_class_id`` has one value for disorders and findings, so it
    cannot tell a disease from a symptom.
    """

    def build() -> list[dict[str, object]]:
        with urllib.request.urlopen(OHDSI_LIBRARY_URL) as response:
            library = zipfile.ZipFile(io.BytesIO(response.read()))
        cohorts = _ohdsi_condition_cohorts(library)
        diseases = bq.query(
            f"""
            SELECT c.concept_id, CONCAT(c.vocabulary_id, '/', c.concept_code) AS code, c.concept_name
            FROM `{bq.cdr}.concept` c
            JOIN `{bq.cdr}.concept_ancestor` ca ON ca.descendant_concept_id = c.concept_id
            JOIN `{bq.cdr}.concept` disease ON disease.concept_id = ca.ancestor_concept_id
            WHERE disease.vocabulary_id = 'SNOMED'
              AND disease.concept_code = '{SNOMED_DISEASE_CODE}'
              AND disease.standard_concept = 'S'
              AND c.concept_id IN UNNEST(@roots)
            """,
            "diseases",
            roots=sorted(cohorts),
        )
        if diseases.num_rows == 0:
            raise RuntimeError("no disease of the OHDSI Phenotype Library is in this dataset")
        entries = [
            {
                "concept_id": cid,
                "concept_code": code,
                "concept_name": name or cohorts[cid]["cohortName"],
                "ohdsi_cohort_id": int(cohorts[cid]["cohortId"]),
                "ohdsi_cohort_name": cohorts[cid]["cohortName"],
                "status": cohorts[cid].get("status", ""),
            }
            for cid, code, name in sorted(_rows(diseases))
        ]
        return sorted(entries, key=lambda entry: entry["concept_name"].lower())

    return _cache_json(cache_dir / "ohdsi_disease_phenotypes.json", build)


def _duckdb_connection(cache_dir: Path) -> duckdb.DuckDBPyConnection:
    """DuckDB with half of the free memory. It spills to disk beyond that, where Polars was killed.

    Keeping the insertion order would double what a sort needs, and nothing here relies on it.
    """
    spill_dir = cache_dir / "duckdb_spill"
    spill_dir.mkdir(exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"PRAGMA memory_limit='{max(4, int(psutil.virtual_memory().available * 0.5 / 1e9))}GB'")
    con.execute(f"PRAGMA temp_directory='{spill_dir.as_posix()}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    return con


def _atom_map(atom_idx: dict[str, int]) -> pa.Table:
    return pa.table({
        "code": pa.array(list(atom_idx), type=pa.string()),
        "atom": pa.array(list(atom_idx.values()), type=pa.uint32()),
    })


def _cached_value_stats(
    all_events_path: Path,
    atom_idx: dict[str, int],
    cache_dir: Path,
    source_key: str,
    vocab_key: str,
) -> dict[str, dict[str, float]]:
    """Median and 1.4826 * MAD of each atom's values in the training split.

    Statistics are per *atom*, not per source code. Several codes can collapse
    into one atom and the model holds one (μ, σ) per atom, so per-code values
    would be decided by whichever code was read last. Each atom is reported
    under its first source code, which the loader maps back to the atom.

    Atoms with fewer than ``THRESHOLD`` values have no statistics; a prior from other
    labs would be in other units. If more than half of the values are the same,
    the MAD is 0 and σ is the standard deviation, or 1 for a constant.
    """

    def build() -> dict[str, dict[str, float]]:
        con = _duckdb_connection(cache_dir)
        try:
            events = f"read_parquet('{all_events_path.as_posix()}')"
            subjects = con.execute(f"SELECT DISTINCT subject_id FROM {events}").fetchnumpy()["subject_id"].tolist()
            con.register("train", pa.table({"subject_id": [s for s in subjects if split_for_subject(s) == "train"]}))
            con.register("atom_map", _atom_map(atom_idx))
            # A table, so that the median and the MAD do not both read a billion rows.
            con.execute(
                f"""
                CREATE TEMP TABLE filtered_events AS
                SELECT am.atom, e.value
                FROM {events} e
                JOIN train USING (subject_id)
                JOIN atom_map am USING (code)
                WHERE e.value IS NOT NULL AND isfinite(e.value) AND ABS(e.value) < 1e308
                """
            )
            rows = con.execute(
                f"""
                WITH med AS (
                    SELECT atom, MEDIAN(value) AS mu, COUNT(*) AS n
                    FROM filtered_events GROUP BY atom HAVING COUNT(*) >= {THRESHOLD}
                )
                SELECT m.atom, m.mu, 1.4826 * MEDIAN(ABS(f.value - m.mu)), STDDEV_POP(f.value)
                FROM med m JOIN filtered_events f USING (atom)
                GROUP BY m.atom, m.mu
                """
            ).fetchall()
        finally:
            con.close()
        first_code: dict[int, str] = {}
        for code in sorted(atom_idx):
            first_code.setdefault(atom_idx[code], code)
        return {first_code[atom]: {"mu": mu, "sigma": mad or sd or 1.0} for atom, mu, mad, sd in rows}

    return _cache_json(cache_dir / f"value_stats-atom-v2-{source_key}-{vocab_key}.json", build)


def _build_final_events_with_duckdb(
    all_events_path: Path, atom_idx: dict[str, int], final_path: Path, cache_dir: Path
) -> None:
    """Replace codes by atoms, drop repeats, and sort each subject's events by time.

    One sort over a billion rows filled the disk with 24 GB of sort runs. So the rows
    are first split by ``subject_id % FINAL_EVENTS_SHARDS``, and each part is sorted
    and appended on its own. The subjects are then not in order in the file, but
    each one's rows are contiguous, which is all that subjects.parquet needs.
    """
    if final_path.exists():
        _log(f"cached: {final_path.name}")
        return
    work_dir = cache_dir / "duckdb_final_work"
    shutil.rmtree(work_dir, ignore_errors=True)
    con = _duckdb_connection(cache_dir)
    try:
        con.register("atom_map", _atom_map(atom_idx))
        con.execute(
            f"""
            COPY (
                SELECT e.subject_id,
                       e.time_seconds,
                       am.atom AS atom,
                       e.value,
                       CAST(e.role AS UTINYINT) AS role,
                       CAST(e.subject_id % {FINAL_EVENTS_SHARDS} AS INTEGER) AS shard
                FROM read_parquet('{all_events_path.as_posix()}') e
                JOIN atom_map am USING (code)
            ) TO '{work_dir.as_posix()}'
            (FORMAT PARQUET, PARTITION_BY (shard), COMPRESSION ZSTD)
            """
        )
        tmp = final_path.with_suffix(".tmp")
        writer: pq.ParquetWriter | None = None
        rows = 0
        for k in range(FINAL_EVENTS_SHARDS):
            shard_dir = work_dir / f"shard={k}"
            if not shard_dir.exists():
                continue
            # The same diagnosis is often repeated at one time, and a combined drug can
            # name an ingredient twice. MAX keeps a number if any of the rows has one,
            # and MIN the most specific role, since they are numbered in that order.
            sorted_path = work_dir / "sorted.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT subject_id,
                           time_seconds,
                           atom,
                           MAX(value) AS value,
                           CAST(MIN(role) AS UTINYINT) AS role
                    FROM read_parquet('{shard_dir.as_posix()}/*.parquet', hive_partitioning = false)
                    GROUP BY subject_id, time_seconds, atom
                    ORDER BY subject_id, time_seconds, atom
                ) TO '{sorted_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            for batch in pq.ParquetFile(sorted_path).iter_batches(batch_size=1_000_000):
                writer = writer or pq.ParquetWriter(tmp, batch.schema, compression="zstd")
                writer.write_batch(batch)
                rows += batch.num_rows
            shutil.rmtree(shard_dir)
            _log(f"final events: part {k + 1} of {FINAL_EVENTS_SHARDS}, {rows:,} rows")
    finally:
        con.close()
    if writer is None:
        raise RuntimeError("no event has a code that is in the vocabulary")
    writer.close()
    tmp.replace(final_path)
    shutil.rmtree(work_dir)


def _collapsed_targets(bq: BigQuery, cache_dir: Path, source_key: str) -> dict[str, str]:
    """Which code stands for each code: itself, or an ancestor that enough people have."""

    def build() -> dict[str, str]:
        own = dict(_cache_json(
            cache_dir / f"own_counts-{source_key}.json",
            lambda: list(_rows(bq.query(_own_counts_sql(bq.cdr), "people per concept"))),
        ))
        coverage, ancestors = _cached_coverage_and_ancestors(bq, list(own), cache_dir)
        ids = own.keys() | coverage.keys() | {a for above in ancestors.values() for a in above}
        code_of = _cached_concept_codes(bq, ids, cache_dir)
        own_by_code = {code_of[cid]: n for cid, n in own.items() if cid in code_of}
        own_by_code.update(_rows(bq.query(_observation_string_value_counts_sql(bq.cdr), "people per text answer")))
        return collapse_targets(
            own_by_code,
            {code_of[cid]: n for cid, n in coverage.items() if cid in code_of},
            {
                code_of[cid]: {code_of[a]: hops for a, hops in above.items() if a in code_of}
                for cid, above in ancestors.items() if cid in code_of
            },
            threshold=THRESHOLD,
        )

    return _cache_json(cache_dir / f"collapsed_targets-{source_key}.json", build)


def main(argv: list[str] | None = None) -> None:
    global TINY
    parser = argparse.ArgumentParser(description="Build genterp's training data from the All of Us OMOP tables.")
    parser.add_argument(
        "--tiny", action="store_true", help=f"Take 1 in {TINY_PERSON_MOD} people. The cache is separate from a full run's."
    )
    TINY = parser.parse_args(argv).tiny

    install_crash_diagnostics()
    cdr = os.environ.get("WORKSPACE_CDR")
    if not cdr:
        raise SystemExit("WORKSPACE_CDR is not set; it names the dataset, as <project>.<dataset>")
    bq = BigQuery(cdr)
    out_dir = Path.home() / "genterp" / "etl"
    cache_dir = out_dir / "cache" / _cache_key(cdr)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _log(f"dataset={cdr} cache={cache_dir} tiny={TINY}")
    for leftover in cache_dir.rglob("*.tmp"):
        leftover.unlink()

    all_events_path = cache_dir / "all_events.parquet"
    if not all_events_path.exists():
        bq.export(_all_events_sql(cdr), "all_events", all_events_path)
    source_key = _path_fingerprint(all_events_path)

    # Atoms keep their numbers, so a model trained on an earlier vocabulary can go on.
    target_of = _collapsed_targets(bq, cache_dir, source_key)
    registry_path = out_dir / "atom_registry.json"
    atom_registry = build_atom_registry(
        target_of.values(), json.loads(registry_path.read_text()) if registry_path.exists() else None
    )
    atom_idx = materialize_atom_indices(target_of, atom_registry)
    _write_json(registry_path, atom_registry)
    _write_json(out_dir / "vocab.json", atom_idx)
    _cached_ohdsi_disease_phenotypes(bq, cache_dir)

    vocab_key = _stable_json_fingerprint(atom_idx)
    stats = _cached_value_stats(all_events_path, atom_idx, cache_dir, source_key, vocab_key)
    _write_json(out_dir / "value_stats.json", stats)
    final_events_path = cache_dir / f"events-{source_key}-{vocab_key}-atom-v1.parquet"
    _build_final_events_with_duckdb(all_events_path, atom_idx, final_events_path, cache_dir)
    _publish(final_events_path, out_dir / "events.parquet")

    persons_sql = f"""
        SELECT
          CAST(person_id AS INT64) AS subject_id,
          {_sex_sql()} AS sex,
          UNIX_SECONDS(COALESCE(
            birth_datetime,
            TIMESTAMP(DATE(year_of_birth, COALESCE(month_of_birth, 1), COALESCE(day_of_birth, 1)))
          )) AS birth_seconds
        FROM `{cdr}.person`
        WHERE TRUE{_tiny_predicate("person_id")}
    """
    censor_sql = f"""
        WITH obs_end AS (
          SELECT person_id,
                 MAX(observation_period_end_date) AS observation_end
          FROM `{cdr}.observation_period`
          WHERE TRUE{_tiny_predicate("person_id")}
          GROUP BY person_id
        ),
        death AS (
          SELECT person_id,
                 MIN(COALESCE(death_date, DATE(death_datetime))) AS death_date
          FROM `{cdr}.aou_death`
          WHERE COALESCE(death_date, DATE(death_datetime)) IS NOT NULL
            {_tiny_predicate("person_id")}
          GROUP BY person_id
        )
        SELECT
          CAST(o.person_id AS INT64) AS subject_id,
          UNIX_SECONDS(TIMESTAMP(LEAST(
            o.observation_end,
            COALESCE(d.death_date, o.observation_end)
          ))) AS censor_seconds
        FROM obs_end o
        LEFT JOIN death d ON d.person_id = o.person_id
    """
    persons = _cache_parquet(cache_dir / "persons-sex-at-birth.parquet", lambda: pl.from_arrow(bq.query(persons_sql, "persons")))
    censor = _cache_parquet(cache_dir / "censor.parquet", lambda: pl.from_arrow(bq.query(censor_sql, "end of follow-up")))
    offsets = (
        pl.scan_parquet(final_events_path)
        .select("subject_id")
        .with_row_index("row")
        .group_by("subject_id")
        .agg(pl.col("row").min().alias("start"), pl.col("row").max().alias("end"))
        .collect(engine="streaming")
    )
    subjects = (
        offsets.join(persons, on="subject_id")
        .join(censor, on="subject_id")
        .with_columns(pl.col("subject_id").map_elements(split_for_subject, return_dtype=pl.Utf8).alias("split"))
        .sort("subject_id")
    )
    tmp = out_dir / "subjects.tmp"
    subjects.write_parquet(tmp)
    tmp.replace(out_dir / "subjects.parquet")
    splits = dict(subjects["split"].value_counts().iter_rows())
    _log(f"done: {len(set(atom_idx.values())):,} atoms, {len(stats):,} of them with values, {subjects.height:,} people {splits}")


if __name__ == "__main__":
    main()
