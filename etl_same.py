"""Compare what two versions of the ETL wrote."""
import json, os, subprocess, sys
from pathlib import Path
import polars as pl
here = Path(__file__).resolve().parent
old_root, new_root, library, out = (Path(a).resolve() for a in sys.argv[1:5]); control = sys.argv[5:] == ["control"]
bad = 0
for args in ([], ["--tiny"]):
    found = {}
    for side, root in (("old", old_root), ("new", new_root)):
        home = out / (side + "".join(args)); home.mkdir(parents=True)
        done = subprocess.run([sys.executable, str(here / "etl_run.py"), str(root), str(library), *args], env={**os.environ, "HOME": str(home), "BREAK": "1" if control and side == "new" else ""}, capture_output=True, text=True)
        text = done.stdout + done.stderr
        print(side, *args, "exit", done.returncode, "lines", text.count("\n"), *[l for l in text.splitlines() if l.startswith("QUERIES")])
        if done.returncode: print(text[-4000:]); sys.exit(1)
        etl = home / "genterp" / "etl"; [cache] = (etl / "cache").iterdir(); x = {}
        for f in ("vocab.json", "atom_registry.json", "value_stats.json"): x[f] = json.loads((etl / f).read_text())
        for f in ("events.parquet", "subjects.parquet"): x[f] = pl.read_parquet(etl / f)
        x["subjects.parquet"] = x["subjects.parquet"].drop("temporal_ood", strict=False)
        for start in ("coverage_and_ancestors", "own_counts", "collapsed_targets", "ohdsi_disease"):
            [f] = cache.glob(start + "*.json"); x[start] = json.loads(f.read_text())
        x["own_counts"].sort()
        x["concept_codes"] = sorted((c, k) for c, k, *_ in json.loads((cache / "concept_codes.json").read_text()))
        found[side] = x
    for name, a in found["old"].items():
        b = found["new"][name]
        same = a.equals(b) and a.schema == b.schema if isinstance(a, pl.DataFrame) else a == b
        size = a.shape if isinstance(a, pl.DataFrame) else len(a)
        print("same     " if same else "DIFFERENT", name, size, "" if same else (b.shape if isinstance(b, pl.DataFrame) else len(b), getattr(a, "schema", ""), getattr(b, "schema", "")))
        bad += not same
        if not same and isinstance(a, dict): print([(k, a.get(k), b.get(k)) for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)][:5])
        if not same and isinstance(a, list): print([p for p in zip(a, b) if p[0] != p[1]][:3])
    e, s = found["old"]["events.parquet"], found["old"]["subjects.parquet"]
    print("roles", dict(sorted(e["role"].value_counts().iter_rows())), "with value", e["value"].count(), "splits", dict(s["split"].value_counts().iter_rows()), "text codes", sum("=str:" in c for c in found["old"]["vocab.json"]))
if control: print("a deliberately different rule was noticed in", bad, "tables"); sys.exit(not bad)
print("END", "failed" if bad else "passed"); sys.exit(bool(bad))
