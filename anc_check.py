"""Ancestor tables: the same from both builders, and vectors that stay with their concepts."""
import json, os, subprocess, sys
from pathlib import Path

ROW = r'''
import dataclasses, sys, torch
from genterp.modeling import GenterpConfig
from genterp.train import GenterpForCausalLM, GenterpHFConfig
def model(table, concepts):
    more = {"n_ancestor_cols": 2} if "n_ancestor_cols" in {f.name for f in dataclasses.fields(GenterpConfig)} else {}
    m = GenterpForCausalLM(GenterpHFConfig(genterp_cfg=dict(n_atoms=len(table), dim=16, n_heads=2, n_layers=2, n_ancestor_rows=len(concepts), **more)))
    e = m.model.embed
    if hasattr(e, "set_ancestors"): e.set_ancestors(torch.tensor(table), torch.tensor(concepts))
    else: e.set_ancestor_ids(torch.tensor(table))
    return m, e
old, e = model([[0, 0], [1, 0], [2, 3]], [10, 20, 30])
with torch.no_grad(): e.ancestor_embedding.weight[1:] = torch.tensor([10.0, 20, 30])[:, None]
new, f = model([[0, 0], [2, 0], [3, 1], [4, 0]], [5, 10, 30, 40])
new.configure_atom_registry_remap({"A": 1, "B": 2}, {"A": 1, "B": 2, "C": 3})
new.load_state_dict(old.state_dict())
print("VECTORS", [int(x) for x in f.ancestor_embedding.weight[1:, 0]])
'''

old_root, new_root, etl_home = (Path(a).resolve() for a in sys.argv[1:4])
def run(root, home, *args):
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": str(root)}
    done = subprocess.run([sys.executable, *args], cwd=root, env=env, capture_output=True, text=True)
    if done.returncode: print((done.stdout + done.stderr)[-3000:]); sys.exit(1)
    return done.stdout.strip()

import numpy as np
tables = []
for root in (old_root, new_root):
    print(root.name, run(root, etl_home, "-c", "import sys; sys.argv = ['x']; import scripts.build_ancestors as b; print(b.__file__); b.main()").splitlines()[-1])
    data = np.load(etl_home / "genterp" / "etl" / "ancestors.npz")
    tables.append((data["ancestor_ids"], data["ancestor_concepts"] if "ancestor_concepts" in data else data["node_to_cid"]))
    (etl_home / "genterp" / "etl" / "ancestors.npz").unlink()
(a, a_of), (b, b_of) = tables
same = a.shape == b.shape and (a == b).all() and a.dtype == b.dtype and a_of.shape == b_of.shape and (a_of == b_of).all()
print("made-up OMOP tables: atoms, most ancestors", b.shape, "ancestors", len(b_of), "atoms with ancestors", int((b > 0).any(1).sum()), "same table:", same)
print("concepts [10, 20, 30] become [5, 10, 30, 40]; right is [0, 10, 30, 0]")
before, after = (run(root, etl_home, "-c", ROW).splitlines()[-1] for root in (old_root, new_root))
print("old code:", before); print("new code:", after)
good = same and len(b_of) > 5 and after == "VECTORS [0, 10, 30, 0]" and before != after
print("ANCESTORS", "passed" if good else "failed"); sys.exit(not good)
