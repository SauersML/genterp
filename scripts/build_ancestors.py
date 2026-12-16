"""Write ``etl/ancestors.npz``, the ancestor table of :class:`genterp.modeling.AtomEmbedding`.

It reads what ``scripts.aou_etl`` wrote; no BigQuery. An atom gets the closest
ancestors of every source code that collapses to it.

  ancestor_ids      : (n_atoms, max_anc) int64  rows of the ancestors from 1, padded with 0
  ancestor_concepts : (n_ancestors,)     int64  concept id of each row, from row 1 on

    python -m scripts.build_ancestors
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from genterp.vocab import newest_etl_cache

MAX_ANCESTORS = 16  # SNOMED chains are 5 to 12 deep, but an atom can have thousands of ancestors.


def ancestor_table(
    vocab: dict[str, int],
    n_atoms: int,
    concept_of: dict[str, int],
    ancestors: dict[int, list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """The two arrays, from ``{code: atom}``, ``{code: concept}`` and ``{concept: [(ancestor, steps)]}``."""
    steps_to: list[dict[int, int]] = [{} for _ in range(n_atoms)]
    for code, atom in vocab.items():
        # Text answers ("VOCAB/CODE=str:...") are no OMOP concepts.
        for ancestor, steps in ancestors.get(concept_of.get(code), ()):
            if steps > 0:  # At 0 steps is the concept itself, which has its own embedding.
                steps_to[atom][ancestor] = min(steps, steps_to[atom].get(ancestor, steps))
    closest = [sorted(steps, key=lambda concept: (steps[concept], concept))[:MAX_ANCESTORS] for steps in steps_to]
    concepts = sorted({concept for row in closest for concept in row})
    row_of = {concept: row for row, concept in enumerate(concepts, 1)}
    ids = np.zeros((n_atoms, max(map(len, closest))), dtype=np.int64)
    for atom, row in enumerate(closest):
        ids[atom, : len(row)] = [row_of[concept] for concept in row]
    return ids, np.array(concepts, dtype=np.int64)


def main() -> None:
    etl = Path.home() / "genterp" / "etl"
    codes, closure = (json.loads(path.read_text()) for path in newest_etl_cache(etl))
    ids, concepts = ancestor_table(
        json.loads((etl / "vocab.json").read_text()),
        # The model has a row for every atom of the registry, also for those that the vocabulary lost.
        max(json.loads((etl / "atom_registry.json").read_text()).values()) + 1,
        {code: concept for concept, code, *_ in codes},
        dict(closure["ancestors"]),
    )
    tmp = etl / ".ancestors.tmp.npz"
    np.savez_compressed(tmp, ancestor_ids=ids, ancestor_concepts=concepts)
    tmp.replace(etl / "ancestors.npz")
    print(f"ancestors.npz: {(ids > 0).any(1).sum():,} of {len(ids):,} atoms have ancestors, {len(concepts):,} in all")


if __name__ == "__main__":
    main()
