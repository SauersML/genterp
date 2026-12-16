"""Run two versions of the repository on the same made-up records and compare everything they write."""
import hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

RUNNER = r'''
import dataclasses, hashlib, json, os, random, sys
import numpy as np, torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
import genterp
assert genterp.__file__.startswith(os.getcwd()), genterp.__file__
step = sys.argv[1]
if step == "ancestors":
    import scripts.build_ancestors as b; b.main()
elif step.startswith("train"):
    import genterp.train as t
    t.MAX_STEPS = int(sys.argv[2]); t.WARMUP_STEPS = 5; t.WSD_DECAY_STEPS = 10
    t.LOGGING_STEPS = 5; t.EVAL_STEPS = t.SAVE_STEPS = 15
    seen, inner = [], t.GenterpTrainer.compute_loss
    def noting(self, model, inputs, *args, **kwargs):
        who = [f"{age:.3f}/{sex}/{n}" for age, sex, n in zip(inputs["censor_age"].tolist(), inputs["sex"].tolist(), inputs["length"].tolist())]
        seen.append([self.state.global_step, model.training, type(model).__name__, self.args.world_size, who])
        return inner(self, model, inputs, *args, **kwargs)
    t.GenterpTrainer.compute_loss = noting
    t.main(["--tiny"])
    open(os.path.join(os.environ["HOME"], f"seen-{os.environ.get('RANK', '0')}.json"), "w").write(json.dumps(seen))
elif step == "clt":
    import genterp.clt_train as c
    real = c.CLTTrainingConfig
    c.CLTTrainingConfig = lambda **kw: real(**{**kw, "steps": int(sys.argv[2]), "eval_every": 20, "save_every": 40})
    c.main(["--tiny"])
elif step == "cindex":
    import genterp.eval_cindex as e; e.main(["--tiny"])
elif step == "rollout":
    import genterp.eval_rollout as r; r.main(["--tiny"])
elif step == "demo":
    import runpy; runpy.run_module("genterp", run_name="__main__")
elif step == "parts":
    from genterp._synthetic import make_batch
    from genterp.decode import decode_init, decode_step
    out = {}
    def put(name, x):
        if torch.is_tensor(x): out[name] = [list(x.shape), str(x.dtype), hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()]
        elif dataclasses.is_dataclass(x): [put(f"{name}.{f.name}", getattr(x, f.name)) for f in dataclasses.fields(x)]
        elif isinstance(x, dict): [put(f"{name}.{k}", v) for k, v in x.items()]
        elif isinstance(x, (list, tuple)): [put(f"{name}.{i}", v) for i, v in enumerate(x)]
        else: out[name] = repr(x)
    for seed in range(4):
        for anc in (0, 7):
            for per_subject in (False,):
                for bag in (0.0,):
                    torch.manual_seed(seed)
                    cfg = genterp.GenterpConfig(n_atoms=128, dim=32, n_heads=2, n_layers=3, n_static_blocks=1, k_static_summary=4, n_ancestor_rows=anc, **({'n_ancestor_cols': 3 if anc else 0} if hasattr(genterp.GenterpConfig, 'n_ancestor_cols') else {}), sampled_mark_negatives=16)
                    model = genterp.Genterp(cfg)
                    model.value_mod.set_stats(torch.randn(128), torch.rand(128) + 0.5, torch.rand(128) < 0.5)
                    if anc:
                        table = torch.randint(0, anc + 1, (128, 3)); model.embed.set_ancestors(table, torch.arange(anc)) if hasattr(model.embed, 'set_ancestors') else model.embed.set_ancestor_ids(table)
                        torch.nn.init.normal_(model.embed.ancestor_embedding.weight, std=0.1)
                    batch = make_batch(B=4, T=14, n_atoms=128, seed=seed)
                    if seed == 3: batch["event_pad"][1, 1:] = True; batch["censor_age"][2] = float("nan")
                    for mode in ("train", "eval"):
                        getattr(model, mode)(); model.zero_grad(set_to_none=True)
                        key = f"{seed}/{anc}/{per_subject}/{bag}/{mode}"
                        loss = model.loss(**batch); loss["loss"].backward()
                        put(key, loss)
                        put(key + "/grad", {n: p.grad if p.grad is not None else "none" for n, p in model.named_parameters()})
                    with torch.no_grad():
                        put(key + "/forward", model(**batch, return_transcoder_acts=True))
                        h, cache = decode_init(model, batch)
                        put(key + "/init", h)
                        age = batch["event_ages"].max(1).values
                        for i in range(5):
                            dt, mark = model.tpp.sample(h, min_delta_t=torch.full((4,), 3.0) if i % 2 else None)
                            age = age + dt; h = decode_step(model, cache, mark, age, advance_mask=torch.arange(4) != i)
                            put(f"{key}/step{i}", [dt, mark, h, cache.k, cache.v, cache.valid_length])
                    for rank in (None, 3):
                        torch.manual_seed(seed)
                        clt = genterp.CrossLayerTranscoder(genterp.CLTConfig(n_layers=3, dim=32, n_features=20, off_diagonal_rank=rank))
                        pre, mlp = genterp.harvest_transcoder_acts(model, batch)
                        for _ in range(2):
                            clt.zero_grad(); loss = clt.loss(pre, mlp); loss["loss"].backward()
                            put(f"{key}/clt{rank}", loss); put(f"{key}/clt{rank}/grad", {n: p.grad for n, p in clt.named_parameters()})
                            torch.optim.SGD(clt.parameters(), 0.01).step()
                        put(f"{key}/clt{rank}/state", clt.state_dict())
                        hidden = model(**batch)["hidden"][~batch["event_pad"]].detach()
                        put(f"{key}/clt{rank}/out", genterp.feature_to_output_attribution(clt, model.tpp, hidden, pre, torch.ones(len(pre))))
                        put(f"{key}/clt{rank}/graph", genterp.feature_to_feature_attribution_graph(clt, top_k_per_layer_pair=5, min_abs_weight=0.001 * seed, include_same_layer=seed % 2 == 0))
                        put(f"{key}/clt{rank}/top", genterp.top_activating_examples(model, clt, batch, k=2))
    (os.path.exists("/") and open(os.path.join(os.environ["HOME"], "genterp", "parts.json"), "w").write(json.dumps(out)))
    print(len(out), "tensors and numbers")
'''


def make_etl(home):
    import numpy as np
    import polars as pl
    r = np.random.default_rng(5)
    etl = home / "genterp" / "etl"; cache = etl / "cache" / "made-up"; cache.mkdir(parents=True)
    n_codes = 150
    kinds = ["Condition"] * 70 + ["Drug"] * 30 + ["Measurement"] * 45 + ["Person"] * 5
    codes = [f"{'SNOMED' if k == 'Condition' else 'OTHER'}/{1000 + i}" for i, k in enumerate(kinds)]
    atom = {c: i + 1 for i, c in enumerate(codes)}
    # Conditions 0-9 are diseases with six kinds each; the last three share the atom of the disease.
    parent = {i: (i - 10) % 10 for i in range(10, 70)}
    for i in range(67, 70): atom[codes[i]] = atom[codes[parent[i]]]
    subjects, rows = [], []
    for sid in range(1, 1401):
        split = "train" if sid <= 400 else "validation" if sid <= 480 else "test"
        birth = int(r.integers(-900_000_000, 0)); first = max(birth + int(r.integers(20, 40) * 365.25 * 86400), 400_000_000)
        last = min(first + int(r.uniform(15, 30) * 365.25 * 86400), 1_700_000_000)
        n = 9000 if sid in (3, 450) else int(r.integers(1, 160))
        liked = r.permutation(n_codes)[:25]
        mine = [(birth, int(r.integers(146, 149)), None, 10), (birth, 149, None, 11)]
        for t in np.sort(r.integers(first, last, max(n // 3, 1))):
            for i in r.choice(liked if r.random() < .8 else np.arange(145), size=min(int(r.integers(1, 6)), 25), replace=False):
                if kinds[i] == "Person": continue
                mine.append((int(t), atom[codes[i]], float(r.normal(i, 3)) if kinds[i] == "Measurement" and r.random() < .8 else None, 1 + i % 5))
        if sid % 23 == 0: mine.append((last, 150, None, 9))
        mine.sort(key=lambda x: (x[0], x[1]))
        subjects.append((sid, len(rows), len(rows) + len(mine) - 1, int(sid % 3), birth, last, split))
        rows += [(sid, *m) for m in mine]
    pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time_seconds": pl.Int64, "atom": pl.Int64, "value": pl.Float64, "role": pl.Int64}, orient="row").write_parquet(etl / "events.parquet")
    pl.DataFrame(subjects, schema=["subject_id", "start", "end", "sex", "birth_seconds", "censor_seconds", "split"], orient="row").write_parquet(etl / "subjects.parquet")
    (etl / "vocab.json").write_text(json.dumps(atom))
    registry = {}
    for code in sorted(atom): registry.setdefault(atom[code], code)
    (etl / "atom_registry.json").write_text(json.dumps({code: a for a, code in registry.items()}))
    (etl / "value_stats.json").write_text(json.dumps({codes[i]: {"mu": float(i), "sigma": 3.0} for i in range(100, 145)}))
    (cache / "concept_codes.json").write_text(json.dumps([[5000 + i, c, k, "class", "S", f"concept {i}"] for i, (c, k) in enumerate(zip(codes, kinds))]))
    (cache / "coverage_and_ancestors-1.json").write_text(json.dumps({
        "coverage": [[5000 + i, int(600 - i)] for i in range(n_codes)],
        "ancestors": [[5000 + i, [[5000 + i, 0]] + ([[5000 + parent[i], 1], [5000 + (parent[i] + 1) % 10, 2]] if i in parent else [])] for i in range(n_codes)]}))
    (cache / "ohdsi_disease_phenotypes.json").write_text(json.dumps([{"concept_code": codes[i], "concept_name": f"disease {i}"} for i in range(10)]))
    return codes


def add_a_code(home):
    """A later ETL run: one more atom, which changes the registry and the size of the tables."""
    etl = home / "genterp" / "etl"
    vocab = json.loads((etl / "vocab.json").read_text())
    vocab["SNOMED/9999"] = max(vocab.values()) + 1
    (etl / "vocab.json").write_text(json.dumps(vocab))
    registry = json.loads((etl / "atom_registry.json").read_text())
    registry["SNOMED/9999"] = vocab["SNOMED/9999"]
    (etl / "atom_registry.json").write_text(json.dumps(registry))


def start(side, root, home, step, processes=1):
    env = {**os.environ, "HOME": str(home), "OMP_NUM_THREADS": "1", "PYTHONPATH": str(root), "HF_HUB_OFFLINE": "1", "PYTHONHASHSEED": "0",
           "MKL_CBWR": "COMPATIBLE", "MKL_NUM_THREADS": "1", "ATEN_CPU_CAPABILITY": "default", "OPENBLAS_NUM_THREADS": "1"}
    if home.name.startswith("two-"): env["ACCELERATE_USE_CPU"] = "true"  # Without it, processes on a CPU never connect.
    runner = home.parent / "runner.py"; runner.write_text(RUNNER)
    launch = ["-c", RUNNER] if processes == 1 else ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={processes}", str(runner)]
    done = subprocess.run([sys.executable, *launch, *step], cwd=root, env=env, capture_output=True, text=True, timeout=900)
    print(side, *step, "exit", done.returncode, "lines printed", done.stdout.count("\n") + done.stderr.count("\n"), flush=True)
    return done


CLOCK = re.compile(r"runtime$|per_second$|seconds$|elapsed|_time$|time$|timestamp|^created|^version$")
def tidy(x, home):
    import numpy as np, torch
    if torch.is_tensor(x):
        x = x.detach().cpu().contiguous()
        return f"{tuple(x.shape)} {x.dtype} " + hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes() if x.numel() else b"").hexdigest()
    if isinstance(x, np.ndarray): return f"{x.shape} {x.dtype} " + hashlib.sha256(x.tobytes()).hexdigest()
    if isinstance(x, dict): return {str(k): tidy(v, home) for k, v in x.items() if not CLOCK.search(str(k))}
    if isinstance(x, (list, tuple)): return [tidy(v, home) for v in x]
    if isinstance(x, (str, Path)): return re.sub(r"((?:checkpoint|final)-\d+)-[0-9a-f]{6,}", r"\1-ID", str(x).replace(str(home), "HOME"))
    if isinstance(x, (int, float, bool, type(None))): return repr(x)
    return type(x).__name__ if not hasattr(x, "__dict__") else {"type": type(x).__name__, **tidy(vars(x), home)}

def flat(x, at=""):
    if isinstance(x, dict): return {k: v for key, value in x.items() for k, v in flat(value, f"{at}/{key}").items()}
    if isinstance(x, list): return {k: v for i, value in enumerate(x) for k, v in flat(value, f"{at}/{i}").items()}
    return {at: x}

def everything(home):
    import numpy as np, torch
    from safetensors.torch import load_file
    found = {}
    for p in sorted((home / "genterp").rglob("*")):
        if not p.is_file() or "etl/cache" in str(p): continue
        name = tidy(str(p.relative_to(home / "genterp")), home)
        if p.suffix == ".json": x = json.loads(p.read_text())
        elif p.suffix == ".jsonl": x = [json.loads(line) for line in p.read_text().splitlines()]
        elif p.suffix == ".safetensors": x = load_file(p)
        elif p.suffix in (".pt", ".pth", ".bin"): x = torch.load(p, weights_only=False, map_location="cpu")
        elif p.suffix == ".npz":
            x = dict(np.load(p, allow_pickle=True))
            if "node_to_cid" in x: x["ancestor_concepts"] = x.pop("node_to_cid")
        else: x = hashlib.sha256(p.read_bytes()).hexdigest()
        found.update({f"{name} {k}": v for k, v in flat(tidy(x, home)).items()})
    return found


STEPS = [["ancestors"], ["parts"], ["train", "30", "0"], ["train", "45", "0"], "add", ["ancestors"], ["train", "60", "0"],
         ["clt", "80"], ["clt", "120"], ["cindex"], ["rollout"], ["demo"]]
def go(side, root, out):
    home = out / side; home.mkdir(parents=True)
    make_etl(home)
    printed = {}
    for i, step in enumerate(STEPS):
        if step == "add":  # and start from the final model, not from a checkpoint
            add_a_code(home)
            for old_checkpoint in (home / "genterp" / "runs-tiny").glob("checkpoint-*"): shutil.rmtree(old_checkpoint)
            continue
        done = start(side, root, home, step)
        if done.returncode: print((done.stdout + done.stderr)[-5000:]); sys.exit(1)
        if False: printed[f"printed {i} {step[0]}"] = [l for l in tidy(done.stdout, home).splitlines() if not re.search(r"START|DONE|\] |\d+(\.\d+)?s\b|elapsed|RSS|subj/s", l)]
        if step[0] == "demo": printed["printed demo"] = re.findall(r"loss=\S+ time=\S+ mark=\S+ value=\S+", done.stdout)
        if step[0] == "train":
            text = done.stdout + done.stderr
            for word in ("skipped:", "NaN detected", "shape mismatch", "resuming model weights", "Traceback"): printed[f"printed {i} {word}"] = str(text.count(word))
    return {**everything(home), **flat(printed)}


old_root, new_root, out = (Path(a).resolve() for a in sys.argv[1:4])
print("BEGIN")
old, again, new = go("old", old_root, out), go("again", old_root, out), go("new", new_root, out)
unsteady = {k for k in old.keys() | again.keys() if old.get(k) != again.get(k)}
from collections import Counter
last = lambda k: k.split("/")[-1] if not k.split("/")[-1].isdigit() else "/".join(k.split("/")[-2:])
for word, a, b in (("only from the old code", old, new), ("only from the new code", new, old)):
    print(word, dict(Counter(re.sub(r"\d+", "N", k.split(" ")[0]) + " " + last(k) for k in a.keys() - b.keys()).most_common(60)))
# Named on purpose: options that are written differently and do not change the training on a CPU.
MEANT = re.compile(r"training_args\.bin .*/(label_names|_n_gpu|gradient_checkpointing_kwargs|dataloader_prefetch_factor)(/|$)|genterp_runtime\.json ")
# Averages of the logged loss parts: once in 32 bits and now in 64, so only their last digits may differ.
PART = re.compile(r"/log_history/\d+/(eval_)?(time_nll|mark_nll|value_nll|value_nll_max|value_z_\w+|censor_nll|n_\w+|\w+_per_\w+|group_\S+|worst_group_time_nll)$")
def near(a, b):
    try: return abs(float(a) - float(b)) <= 2e-6 * max(abs(float(a)), abs(float(b)))
    except ValueError: return False
rounded = [k for k in (old.keys() & new.keys()) - unsteady if old[k] != new[k] and PART.search(k) and near(old[k], new[k])]
print("logged averages:", sum(bool(PART.search(k)) for k in old.keys() & new.keys()), "in both,", len(rounded), "differ in the last digits only")
if not any(PART.search(k) for k in new): bad_parts = ["no logged averages"]
else: bad_parts = []
differ = sorted(k for k in (old.keys() & new.keys()) - unsteady - set(rounded) if old[k] != new[k])
bad = [k for k in differ if not MEANT.search(k)] + bad_parts
# Without workers torch reads None as 2.
bad += [k for k in differ if "dataloader_prefetch_factor" in k and (old[k], new[k]) != ("2", "None")]
print("different on purpose:", dict(Counter(f"{last(k)}: {old[k]} -> {new[k]}" for k in differ if MEANT.search(k))))
evals = [v for k, v in new.items() if re.search(r"/log_history/\d+/eval_loss$", k)]
print("validation losses logged, old and new code:", sum("/eval_loss" in k and "log_history" in k for k in old), len(evals), evals[:6])
if not evals: bad.append("no validation loss")
for f in ("cindex_results", "cindex_rollout_results"):
    seen = [v for k, v in new.items() if f in k and re.search(r"/c_index(_lo|_hi)?$", k)]
    print(f, "C-indices and limits:", len(seen), "of them numbers:", sum(v != "None" for v in seen), seen[:12])
    if all(v == "None" for v in seen): bad.append(f + " has no C-index")

print(f"{len(old)} values from the old code, {len(new)} from the new, {len(old.keys() & new.keys())} in both; {len(unsteady)} not repeatable with the old code; {len(bad)} different")
print("not repeatable, per file:", dict(Counter(k.split(" ")[0] for k in unsteady)))
for k in sorted(unsteady)[:25]: print("NOT REPEATABLE", k, "|", str(old.get(k))[:90], "|", str(again.get(k))[:90])
for k in bad[:60]: print("DIFFERENT", k, "|", str(old.get(k))[:120], "|", str(new.get(k))[:120])
print("values per file:", dict(Counter(k.split(" ")[0].split("/")[-1] for k in old).most_common(40)))
for k, v in old.items():
    if "cindex_mean" in k or "resuming" in k or "skipped" in k or "NaN" in k or "warm_start" in k: print("SEEN", k, v)
# The comparison must notice a wrong rule: a copy of the new code in which a case needs events 300 days apart.
wrong_root, wrong_home = out / "wrong-code", out / "wrong"
shutil.copytree(new_root, wrong_root, ignore=shutil.ignore_patterns(".git"))
f = wrong_root / "genterp" / "eval_cindex.py"; text = f.read_text(); assert text.count("CASE_GAP_DAYS = 30.0") == 1
f.write_text(text.replace("CASE_GAP_DAYS = 30.0", "CASE_GAP_DAYS = 300.0"))
shutil.copytree(out / "new", wrong_home)
right = everything(out / "new")
start("right rule, once more,", new_root, wrong_home, ["cindex"])
# Only the file that this step writes: the others are copies, with the path of the folder they came from.
MADE = "cindex_results.json "
repeated = everything(wrong_home)
for k in right:
    if "cindex" in k and right[k] != repeated.get(k): print("MOVED", k, "|", right[k][:150], "|", str(repeated.get(k))[:150])
moved = sum(right[k] != repeated.get(k) for k in right if MADE in k)
print("values that differ with the right rule:", moved, "of", sum(MADE in k for k in right))
if moved: bad.append("the control is not repeatable")
if start("wrong rule", wrong_root, wrong_home, ["cindex"]).returncode: bad.append("wrong rule did not run")
wrong = everything(wrong_home)
noticed = sum(right[k] != wrong.get(k) for k in right if MADE in k)
print("values that differ with a wrong case rule:", noticed)
if not noticed: bad.append("the comparison sees nothing")
for side, root in (("old", old_root), ("new", new_root)):
    home = out / side
    add_a_code(home); start(side, root, home, ["ancestors"])
    done = start(side + ", resumed with one atom more,", root, home, ["train", "75", "0"])
    print("   ", [l for l in (done.stdout + done.stderr).splitlines() if "Error" in l or "final model" in l][-2:])
    if side == "new" and done.returncode: bad.append("resume")
# An atom that has left the vocabulary, but not the registry.
for side, root in (("old", old_root), ("new", new_root)):
    home = out / side; p = home / "genterp" / "etl" / "atom_registry.json"
    registry = json.loads(p.read_text()); registry["SNOMED/retired"] = max(registry.values()) + 1; p.write_text(json.dumps(registry))
    start(side, root, home, ["ancestors"]); done = start(side + ", with a retired atom,", root, home, ["train", "90", "0"])
    skipped = "shape mismatch" in done.stdout + done.stderr
    print("   ", side, "code trained", "WITHOUT its ancestor table" if skipped else "with its ancestor table")
    if side == "new" and (skipped or done.returncode): bad.append("retired atom")
# The new code evaluates the final model that the oldest code saved: the weights are the same, so must the results be.
def after(side):
    home = out / f"loaded-{side}"
    shutil.copytree(out / f"two-{side}", home)
    done = start(f"new code on the final model of the {side} code,", new_root, home, ["cindex"])
    if done.returncode: print((done.stdout + done.stderr)[-3000:])
    return {k: v for k, v in everything(home).items() if MADE in k and not done.returncode}
# Two processes, as accelerate starts them on a machine with two GPUs, and one with the same data.
oldest_root = Path(sys.argv[4]).resolve()
two, watched = {}, {}
for side, root in (("one", new_root), ("oldest", oldest_root), ("old", old_root), ("again", old_root), ("new", new_root)):
    home = out / f"two-{side}"; home.mkdir(); make_etl(home)
    start(side, root, home, ["ancestors"])
    count = 1 if side == "one" else 2
    done = start(f"{side}, {count} connected,", root, home, ["train", "30", "0"], processes=count)
    if done.returncode:
        print((done.stdout + done.stderr)[-6000:])
        bad.append(f"{side} did not run")
        continue
    two[side] = everything(home)
    watched[side] = [json.loads((home / f"seen-{rank}.json").read_text()) for rank in range(count)]
    for rank, rows in enumerate(watched[side]):
        print("  ", side, "process", rank, "of", {r[3] for r in rows}, "trains", {r[2] for r in rows if r[1]}, "evaluates", {r[2] for r in rows if not r[1]})
        if {r[3] for r in rows} != {count}: bad.append(f"{side}: processes are not connected")
def scored(values):
    """Subjects behind the logged group losses of each evaluation."""
    seen = {}
    for k, v in values.items():
        m = re.search(r"trainer_state\.json .*/log_history/(\d+)/eval_group_sex_\w+_n$", k)
        if m and "checkpoint-30" in k: seen[m[1]] = seen.get(m[1], 0) + float(v)
    return sorted(seen.values())
for side, ranks in watched.items():
    for step in sorted({r[0] for r in ranks[0] if not r[1]}):
        parts = [[who for r in rows if not r[1] and r[0] == step for who in r[4]] for rows in ranks]
        print(f"   {side}, evaluation at step {step}: subjects per process {[len(p) for p in parts]}, different ones in all {len(set(sum(parts, [])))}")
    steps = sorted({r[0] for r in ranks[0] if r[1]})
    same = [s for s in steps if len(ranks) == 2 and {w for r in ranks[0] if r[1] and r[0] == s for w in r[4]} & {w for r in ranks[1] if r[1] and r[0] == s for w in r[4]}]
    print(f"   {side}: {len(steps)} training steps, in {len(same)} both processes had the same subject")
people = {side: scored(values) for side, values in two.items()}
print("subjects behind the logged group losses:", people)
if people.get("new") != people.get("one") or not people.get("one"): bad.append("subjects missing with two processes")
if not people.get("old") or max(people["old"]) >= max(people["one"]): bad.append("the old code had them all: this check sees nothing")
for side in ("oldest", "old"):
    if side not in two or "new" not in two or "again" not in two: continue
    shared = [k for k in two[side].keys() & two["new"].keys() if not MEANT.search(k) and (side == "oldest" or two["old"][k] == two["again"].get(k))]
    apart = [k for k in shared if two[side][k] != two["new"][k] and not PART.search(k)]
    weights = sum("model.safetensors" in k for k in shared)
    print(f"two processes, {side} and new: {len(shared)} values in both, {weights} of them weights; {len(apart)} different")
    for k in sorted(apart)[:40]: print("DIFFERENT with two processes", side, k, "|", two[side][k][:120], "|", two["new"][k][:120])
    if apart or not weights: bad.append(f"two processes differ from the {side} code")
alone = [k for k in two.get("one", {}) if "checkpoint-30/model.safetensors" in k and two["one"][k] != two.get("new", {}).get(k)]
print("weights after 30 steps that differ between one process and two:", len(alone))
if not alone: bad.append("two processes trained like one")
loaded, own = after("oldest"), after("new")
numbers = sum(bool(re.search(r"/c_index$", k)) and v != "None" for k, v in own.items())
unlike = [k for k in loaded.keys() | own.keys() if loaded.get(k) != own.get(k)]
print("results for the oldest and the new final model:", len(loaded), len(own), "values,", numbers, "C-indices,", len(unlike), "different", unlike[:5])
if unlike or not numbers: bad.append("the final model of the oldest code")
print("REASONS", bad)
print("END", "failed" if bad else "passed")
sys.exit(bool(bad))
