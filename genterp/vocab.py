"""Hierarchical SNOMED collapse with stable append-only atom identity."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

PAD_ATOM_ID = 0
FIRST_ATOM_ID = 1

# Where an event comes from, the ``role`` column of events.parquet. If one atom has two
# sources at one time, the lower number stays.
ROLE_CONDITION = 0
ROLE_PROCEDURE = 1
ROLE_VISIT = 2
ROLE_DEVICE = 3
ROLE_DRUG_INGREDIENT = 4
ROLE_MEASUREMENT = 5
ROLE_OBSERVATION_QUESTION = 6
ROLE_OBSERVATION_ANSWER = 7
ROLE_OBSERVATION_STRING = 8
ROLE_DEATH = 9
ROLE_DEMOGRAPHIC_RACE = 10
ROLE_DEMOGRAPHIC_ETHNICITY = 11


def collapse_targets(
    own_counts: dict[str, int],
    coverage: dict[str, int],
    ancestors: dict[str, dict[str, int]],
    threshold: int = 500,
) -> dict[str, str]:
    """Return ``{code: the code that stands for it}``.

    ``coverage[c]`` counts the people with c or any descendant of c. It is fixed, so
    a code with several parents is not counted twice, as it would be if counts were
    passed up from child to parent.

    A code that ``threshold`` people have stands for itself. Any other goes to the
    ancestor with enough coverage that covers the fewest people, then the closest,
    then the first by name. A code without such an ancestor is dropped.
    """
    if threshold < 1:
        raise ValueError("threshold must be >= 1")

    targets: dict[str, str] = {}
    for c, own in own_counts.items():
        if own >= threshold:
            targets[c] = c
            continue
        eligible = [
            (a, h) for a, h in ancestors.get(c, {}).items()
            if coverage.get(a, 0) >= threshold
        ]
        if not eligible:
            continue
        best, _ = min(eligible, key=lambda ah: (coverage[ah[0]], ah[1], ah[0]))
        targets[c] = best
    return targets


def newest_etl_cache(etl_dir: Path) -> tuple[Path, Path]:
    """The concept_codes.json and coverage_and_ancestors-*.json of the latest ETL run."""
    codes = max(etl_dir.glob("cache/*/concept_codes.json"), key=lambda p: p.parent.stat().st_mtime, default=None)
    if codes is None:
        raise FileNotFoundError(f"no ETL cache under {etl_dir / 'cache'}; run scripts/aou_etl.py first")
    closures = codes.parent.glob("coverage_and_ancestors-*.json")
    closure = max(closures, key=lambda p: p.stat().st_mtime, default=None)
    if closure is None:
        raise FileNotFoundError(f"no coverage_and_ancestors-*.json under {codes.parent}")
    return codes, closure


def validate_atom_registry(registry: dict[str, int]) -> None:
    """Reject registries that cannot safely define atom-table row identity."""
    seen: set[int] = set()
    for code, atom_id in registry.items():
        if not isinstance(code, str) or not code:
            raise ValueError("atom registry codes must be non-empty strings")
        if not isinstance(atom_id, int) or atom_id < FIRST_ATOM_ID:
            raise ValueError(f"atom registry id for {code!r} must be >= {FIRST_ATOM_ID}")
        if atom_id in seen:
            raise ValueError(f"duplicate atom registry id: {atom_id}")
        seen.add(atom_id)


def build_atom_registry(
    canonical_atom_codes: Iterable[str],
    existing_registry: dict[str, int] | None = None,
) -> dict[str, int]:
    """Append new canonical atom codes without moving existing ids.

    ``PAD_ATOM_ID`` is reserved for padding and is never represented in the
    registry. Historical atoms can remain in the registry even if a later CDR
    refresh no longer emits them; keeping their rows is what makes checkpoint
    identity stable.
    """
    registry = dict(existing_registry or {})
    validate_atom_registry(registry)
    next_id = max(registry.values(), default=PAD_ATOM_ID) + 1
    for code in sorted(set(canonical_atom_codes)):
        if code in registry:
            continue
        registry[code] = next_id
        next_id += 1
    return registry


def materialize_atom_indices(targets: dict[str, str], registry: dict[str, int]) -> dict[str, int]:
    """Convert collapsed targets into ``source_code -> stable_atom_id``."""
    validate_atom_registry(registry)
    missing = sorted(set(targets.values()) - set(registry))
    if missing:
        preview = ", ".join(missing[:5])
        suffix = f", +{len(missing) - 5} more" if len(missing) > 5 else ""
        raise ValueError(f"atom registry is missing canonical codes: {preview}{suffix}")
    return {code: registry[target] for code, target in targets.items()}
