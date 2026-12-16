"""Run the three notebook cells on a made-up run and keep their figures."""
import os, runpy, shutil, sys, types
from pathlib import Path

library, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
here = Path(__file__).resolve().parent
exec(compile((here / "whole_run.py").read_text().split("old_root, new_root, out =")[0], "whole_run", "exec"))
go("new", here, out)
run_home, etl_home = out / "new", out / "etl"
etl_home.mkdir()
done = subprocess.run([sys.executable, str(here / "etl_run.py"), str(here), str(library), "--tiny"], env={**os.environ, "HOME": str(etl_home)}, capture_output=True, text=True)
if done.returncode: print((done.stdout + done.stderr)[-3000:]); sys.exit(1)
shutil.copytree(run_home / "genterp" / "runs-tiny", etl_home / "genterp" / "runs-tiny")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fake = types.ModuleType("google.cloud.bigquery")
fake.ArrayQueryParameter = lambda name, kind, values: values
fake.QueryJobConfig = lambda query_parameters: query_parameters[0]
fake.Client = lambda: types.SimpleNamespace(query=lambda sql, job_config: [{"concept_id": i, "concept_name": f"the name of {i}"} for i in job_config])
import google.cloud; google.cloud.bigquery = fake; sys.modules["google.cloud.bigquery"] = fake
os.environ["WORKSPACE_CDR"] = "p.d"
(here / "figures").mkdir(); bad = 0
for cell, home in (("clt_plot", run_home), ("cindex_plot", run_home), ("loss_plot", etl_home)):
    os.environ["HOME"] = str(home); shown = []
    def show():
        for n in plt.get_fignums(): plt.figure(n).savefig(here / "figures" / f"{cell}-{len(shown)}.png", dpi=60); shown.append(n)
        plt.close("all")
    plt.show = show
    print("=" * 30, cell)
    try: runpy.run_path(str(here / f"{cell}.txt"))
    except BaseException: import traceback; traceback.print_exc(); bad += 1
    print("figures", len(shown)); bad += not shown
print("END", "failed" if bad else "passed"); sys.exit(bool(bad))
