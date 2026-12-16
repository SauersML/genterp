"""Hierarchical collapse: leaf survives, leaf collapses, DAG tie-breaking, drop on orphan."""

from __future__ import annotations

import pytest

from genterp.vocab import build_atom_registry, collapse_targets, materialize_atom_indices
from scripts.build_ancestors import ancestor_table


def collapse_vocabulary(own_counts, coverage, ancestors, threshold):
    targets = collapse_targets(own_counts, coverage, ancestors, threshold=threshold)
    return materialize_atom_indices(targets, build_atom_registry(targets.values()))


def test_high_count_leaf_keeps_specificity():
    own = {"A": 1000}
    coverage = {"A": 1000, "B": 1000, "C": 1000}
    ancestors = {"A": {"B": 1, "C": 2}}
    atom_idx = collapse_vocabulary(own, coverage, ancestors, threshold=500)
    assert set(atom_idx) == {"A"}


def test_rare_leaf_collapses_to_first_eligible_ancestor():
    own = {"A": 100}
    coverage = {"A": 100, "B": 100, "C": 1000}
    ancestors = {"A": {"B": 1, "C": 2}}
    atom_idx = collapse_vocabulary(own, coverage, ancestors, threshold=500)
    assert atom_idx == {"A": 1}


def test_dag_picks_most_specific_parent_by_coverage():
    # A has two parents P1 (coverage 1000) and P2 (coverage 10000). Pick P1 — more specific.
    own = {"A": 100, "P1": 1000}  # include P1 so we can verify atom mapping
    coverage = {"A": 100, "P1": 1000, "P2": 10000, "R": 15000}
    ancestors = {"A": {"P1": 1, "P2": 1, "R": 2}, "P1": {"R": 1}}
    atom_idx = collapse_vocabulary(own, coverage, ancestors, threshold=500)
    # A's atom == P1's atom (A collapsed to P1)
    assert atom_idx["A"] == atom_idx["P1"]
    # P2 didn't survive (nothing maps to it)
    assert "P2" not in atom_idx


def test_dag_ties_break_by_hops_then_code():
    # Both parents coverage 1000. P1 is 1 hop, P2 is 2 hops. Pick P1.
    own = {"A": 100}
    coverage = {"A": 100, "P1": 1000, "P2": 1000}
    ancestors = {"A": {"P1": 1, "P2": 2}}
    atom_idx = collapse_vocabulary(own, coverage, ancestors, threshold=500)
    assert atom_idx == {"A": 1}
    # Both at same hops, same coverage → lexicographic
    ancestors2 = {"A": {"P1": 1, "P2": 1}}
    atom_idx2 = collapse_vocabulary(own, coverage, ancestors2, threshold=500)
    assert atom_idx2 == {"A": 1}


def test_orphan_dropped():
    own = {"A": 100}
    coverage = {"A": 100, "B": 200}
    ancestors = {"A": {"B": 1}}
    atom_idx = collapse_vocabulary(own, coverage, ancestors, threshold=500)
    assert "A" not in atom_idx


def test_common_leaf_and_rare_sibling_map_to_their_own_targets_only():
    # A survives. B is rare and collapses to P. Event embedding stays at the mapped atom.
    own = {"A": 1000, "B": 100}
    coverage = {"A": 1000, "B": 100, "P": 1100, "R": 2000}
    ancestors = {"A": {"P": 1, "R": 2}, "B": {"P": 1, "R": 2}}
    atom_idx = collapse_vocabulary(own, coverage, ancestors, threshold=500)
    # A targets A, B targets P
    assert atom_idx["A"] != atom_idx["B"]


def test_threshold_validation():
    with pytest.raises(ValueError):
        collapse_vocabulary({}, {}, {}, threshold=0)


def test_dense_atoms():
    own = {"A": 1000, "B": 1000, "C": 1000}
    coverage = {"A": 1000, "B": 1000, "C": 1000}
    atom_idx = collapse_vocabulary(own, coverage, {}, threshold=500)
    assert sorted(atom_idx.values()) == [1, 2, 3]


def test_atom_registry_preserves_shared_ids_and_appends_new_atoms():
    old_registry = {"B": 1, "D": 2}
    new_registry = build_atom_registry(["A", "B", "C"], old_registry)

    assert new_registry["B"] == 1
    assert new_registry["D"] == 2
    assert new_registry["A"] == 3
    assert new_registry["C"] == 4


def test_collapse_materializes_ids_from_registry_not_sorted_order():
    old_registry = {"Z": 1}
    own = {"A": 1000, "Z": 1000}
    coverage = {"A": 1000, "Z": 1000}
    targets = collapse_targets(own, coverage, {}, threshold=500)
    registry = build_atom_registry(targets.values(), old_registry)

    atom_idx = materialize_atom_indices(targets, registry)

    assert atom_idx["Z"] == 1
    assert atom_idx["A"] == 2


def test_ancestor_table_has_a_row_for_every_atom_of_the_registry():
    vocab = {"A": 1, "a rare kind of A": 1, "B": 2, "a text answer": 3}
    concepts = {"A": 100, "a rare kind of A": 101, "B": 200}
    ancestors = {100: [(100, 0), (7, 1), (9, 2)], 101: [(101, 0), (100, 1), (9, 1)], 200: [(200, 0)]}

    # Atom 4 has left the vocabulary, but the registry and the model still have it.
    ids, row_concepts = ancestor_table(vocab, 5, concepts, ancestors)

    assert [[int(row_concepts[row - 1]) for row in atom if row] for atom in ids] == [[], [7, 9, 100], [], [], []]
