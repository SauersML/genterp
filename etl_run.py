"""Run one version's ETL against made-up OMOP tables: BigQuery's SQL is translated and run in DuckDB."""
import datetime, json, os, re, sys, types, io, zipfile
from pathlib import Path
import duckdb, numpy as np, polars as pl, pyarrow as pa, pyarrow.parquet as pq, sqlglot
root, library_path, args = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
package = types.ModuleType("genterp"); package.__path__ = [str(root / "genterp")]; sys.modules["genterp"] = package  # without torch
sys.path.insert(0, str(root))
from scripts import aou_etl as etl
assert etl.__file__.startswith(str(root)), etl.__file__
etl.THRESHOLD = 15
if os.environ.get("BREAK"):  # a control: one rule changed on purpose
    first = etl.VALIDATION_SPLIT_PERCENT; etl.VALIDATION_SPLIT_PERCENT = first + 1; etl.THRESHOLD = 16

con = duckdb.connect(); con.execute("SET TimeZone='UTC'; ATTACH ':memory:' AS p; CREATE SCHEMA p.d")
r = np.random.default_rng(11)
lib = zipfile.ZipFile(library_path)
roots = []
for name in sorted(n for n in lib.namelist() if re.search(r"/inst/cohorts/\d+\.json$", n)):
    for s in json.loads(lib.read(name).decode(errors="replace")).get("ConceptSets", []):
        roots += [int(i["concept"]["CONCEPT_ID"]) for i in s["expression"]["items"]]
roots = sorted(set(roots))[::7]
N = 1500
people = np.arange(1000, 1000 + N)
concept, above, strength = [], [], []
def add(cid, vocab, code, name, standard="S"): concept.append((cid, vocab, code, "Condition", "Clinical Finding", standard, name))
def rel(d, a, hops): above.append((d, a, hops))
DISEASE = 4274025
add(DISEASE, "SNOMED", "64572001", "Disease"); rel(DISEASE, DISEASE, 0)
conditions = []
for i, root_cid in enumerate(roots):
    add(root_cid, "SNOMED", f"r{root_cid}", None if i % 17 == 3 else f"disease {root_cid % 50}"); rel(root_cid, root_cid, 0); conditions.append(root_cid)
    if i % 5: rel(root_cid, DISEASE, 2)
    for j in range(3):
        child = 90_000_000 + 10 * i + j
        add(child, "SNOMED", f"c{child}", f"kind {child}", None if j == 2 else "S"); rel(child, child, 0); rel(child, root_cid, 1); conditions.append(child)
        if i % 5: rel(child, DISEASE, 3)
        if i: rel(child, roots[i - 1], 2)
others = {k: list(range(b, b + n)) for k, b, n in (("LOINC", 3_000_000, 60), ("CPT4", 4_000_000, 60), ("Visit", 9200, 5), ("Device", 5_000_000, 20), ("RxNorm", 1_000_000, 50), ("PPI", 6_000_000, 60), ("Answer", 7_000_000, 40), ("Race", 8500, 5), ("Ethnicity", 38003563, 2))}
for vocab, cids in others.items():
    for cid in cids: add(cid, vocab, str(cid), f"{vocab} {cid}"); rel(cid, cid, 0)
add(4306655, "SNOMED", "419620001", "Death"); rel(4306655, 4306655, 0)
for i in range(120):
    drug = 2_000_000 + i
    for ing in r.choice(others["RxNorm"], 1 + i % 3, replace=False): strength.append((drug, int(ing)))
strength += [(2_000_000, others["RxNorm"][0]), (2_000_001, 0)]
UTC = datetime.timezone.utc
def when(n): return [None if x < .02 else datetime.datetime(1995, 1, 1, tzinfo=UTC) + datetime.timedelta(seconds=float(s)) for x, s in zip(r.random(n), r.integers(0, 28 * 365, n) * 86400 + r.integers(0, 3, n) * 3600)]
def pick(cids, n, zero=.03):
    w = 1 / np.arange(1, len(cids) + 1) ** .7
    out = r.choice(cids, n, p=w / w.sum()); out[r.random(n) < zero] = 0
    return out.astype("int64")
who = lambda n: r.choice(people, n)
def table(name, **cols):
    con.register("incoming", pa.table(cols)); con.execute(f"CREATE TABLE p.d.{name} AS SELECT * FROM incoming"); con.unregister("incoming")
c = list(zip(*concept)); table("concept", **dict(zip(("concept_id", "vocabulary_id", "concept_code", "domain_id", "concept_class_id", "standard_concept", "concept_name"), map(list, c))))
a = list(zip(*above)); table("concept_ancestor", descendant_concept_id=list(a[0]), ancestor_concept_id=list(a[1]), min_levels_of_separation=list(a[2]))
s = list(zip(*strength)); table("drug_strength", drug_concept_id=list(s[0]), ingredient_concept_id=list(s[1]))
for t, cid, at, cids, n in (("condition_occurrence", "condition_concept_id", "condition_start_datetime", conditions, 40000), ("procedure_occurrence", "procedure_concept_id", "procedure_datetime", others["CPT4"], 9000),
        ("visit_occurrence", "visit_concept_id", "visit_start_datetime", others["Visit"], 9000), ("device_exposure", "device_concept_id", "device_exposure_start_datetime", others["Device"], 2000),
        ("drug_exposure", "drug_concept_id", "drug_exposure_start_datetime", range(2_000_000, 2_000_120), 9000)):
    table(t, person_id=who(n), **{cid: pick(list(cids), n), at: when(n)})
n = 20000; value = r.normal(50, 20, n).round(1); value[::50] = np.nan; value[1::400] = np.inf; measured = pick(others["LOINC"], n); value[measured == 3_000_002] = 7.0
table("measurement", person_id=who(n), measurement_concept_id=measured, measurement_datetime=when(n), value_as_number=[None if x < .2 else float(v) for x, v in zip(r.random(n), value)])
n = 16000; texts = ["Zip 123", " zip  123 ", "ZIP\t123", "a@b.org", "call 5551234567", "", "x" * 70, "other", "Other ", "None of these", "é", None]
table("observation", person_id=who(n), observation_concept_id=pick(others["PPI"], n), observation_datetime=when(n), value_as_number=[float(v) if x < .2 else None for x, v in zip(r.random(n), r.integers(0, 10, n))],
      value_as_concept_id=[None if x < .5 else int(v) for x, v in zip(r.random(n), pick(others["Answer"] + others["PPI"][:3], n))], value_as_string=[texts[i] for i in r.integers(0, len(texts), n)])
year = r.integers(1930, 2000, N)
table("person", person_id=people, year_of_birth=year.astype("int64"), month_of_birth=[None if x < .1 else int(m) for x, m in zip(r.random(N), r.integers(1, 13, N))], day_of_birth=[None if x < .1 else int(m) for x, m in zip(r.random(N), r.integers(1, 29, N))],
      birth_datetime=[None if x < .3 else datetime.datetime(int(y), 6, 15, 5, tzinfo=UTC) for x, y in zip(r.random(N), year)], race_concept_id=pick(others["Race"], N, .2), ethnicity_concept_id=pick(others["Ethnicity"], N, .2),
      sex_at_birth_concept_id=[int(x) for x in r.choice([45880669, 45878463, 8507, 8532, 903096], N)])
end = [datetime.date(2015, 1, 1) + datetime.timedelta(days=int(d)) for d in r.integers(0, 3000, 2 * N)]
table("observation_period", person_id=np.concatenate([people[:-20], people[:N - 100]]), observation_period_end_date=end[: 2 * N - 120])
dead = np.concatenate([people[::11], people[::33]]); m = len(dead); dates = [datetime.date(2010, 1, 1) + datetime.timedelta(days=int(d)) for d in r.integers(0, 4000, m)]
table("aou_death", person_id=dead, death_date=[None if i % 7 == 0 else d for i, d in enumerate(dates)], death_datetime=[None if i % 14 == 0 else datetime.datetime(d.year, d.month, d.day, 9, tzinfo=UTC) for i, d in enumerate(dates)],
      primary_death_record=[None if i % 5 == 0 else bool(i % 2) for i in range(m)])

bucket_dir = Path(os.environ["HOME"]) / "bucket"; ran = []
def execute(sql, params):
    sql = sql.replace("HLL_COUNT.INIT(person_id, 12)", "ARRAY_AGG(DISTINCT person_id)").replace("HLL_COUNT.MERGE(cid_sketches.sketch)", "COUNT_PEOPLE(cid_sketches.sketch)")
    for p in params: sql = sql.replace(f"@{p.name}", "[" + ", ".join(map(str, p.values)) + "]")
    out = sqlglot.transpile(sql, read="bigquery", write="duckdb")[0].replace("COUNT_PEOPLE(cid_sketches.sketch)", "LEN(LIST_DISTINCT(FLATTEN(LIST(cid_sketches.sketch))))")
    result = con.execute(out); return result.to_arrow_table() if hasattr(result, "to_arrow_table") else result.fetch_arrow_table()
class Job:
    state = "DONE"; error_result = None; timeline = []; query_plan = []; slot_millis = 0; schema = None; job_id = "job"; ended = None; _properties = {}
    def __init__(self, sql, params):
        ran.append(sql)
        found = re.search(r"uri = '([^']+)'", sql) if "EXPORT DATA" in sql else None
        self.table = execute(sql.split(") AS\n", 1)[1] if found else sql, params); self.destination = None
        if found:
            prefix = found[1].removeprefix("gs://").replace("/part-*.parquet", ""); d = bucket_dir / prefix; d.mkdir(parents=True)
            t = self.table.sort_by([(c, "ascending") for c in ("subject_id", "time_seconds", "code", "role", "value")]); t = t.take(np.random.default_rng(3).permutation(len(t)))
            for i in range(3): pq.write_table(t.slice(i * len(t) // 3, (i + 1) * len(t) // 3 - i * len(t) // 3), d / f"part-{i:012d}.parquet")
    def done(self, **k): return True
    def reload(self, **k): pass
    def to_arrow(self, **k): return self.table
class Client:
    def query(self, sql, job_config=None): return Job(sql, list(job_config.query_parameters or []) if job_config else [])
    def get_job(self, i): raise LookupError(i)
class Blob:
    def __init__(self, path): self.path, self.size, self.name = path, path.stat().st_size, str(path.relative_to(bucket_dir / "made-up-bucket"))
    def download_to_filename(self, to): Path(to).write_bytes(self.path.read_bytes())
    def delete(self): self.path.unlink()
class Storage:
    def bucket(self, name): return name
    def list_blobs(self, bucket, prefix): return [Blob(p) for p in sorted(bucket_dir.rglob("*.parquet"), reverse=True) if str(p.relative_to(bucket_dir / bucket)).startswith(prefix)]
etl.bigquery.Client = Client; etl.storage.Client = Storage
etl.urllib.request.urlopen = lambda url: open(library_path, "rb")
os.environ["WORKSPACE_CDR"] = "p.d"; os.environ["WORKSPACE_BUCKET"] = "gs://made-up-bucket" + ("/a/folder/" if "--tiny" in args else "")
etl.main(args); first = len(ran)
etl.main(args); print("QUERIES first run", first, "second run", len(ran) - first, "left in the bucket", len(list(bucket_dir.rglob("*.parquet"))))
