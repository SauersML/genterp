"""Both versions on made-up machines: the chosen GPU and every option that follows from it."""
import json, os, subprocess, sys
from pathlib import Path

ONE = r'''
import inspect, itertools, json, os, sys
from types import SimpleNamespace as N
import torch, transformers
import genterp.runtime as r, genterp.train as t, genterp.clt_train as c
assert r.__file__.startswith(os.getcwd()), r.__file__
G = 1024**3; out = {}
kinds = [(6, 1), (7, 0), (7, 5), (8, 0), (8, 9), (9, 0), (10, 0)]
sizes = [7.9, 8, 13.9, 14, 15.7, 23.9, 24, 40, 47.9, 48, 79.6, 80, 119, 120, 180]
machines = [[(*k, s, 80)] for k in kinds for s in sizes]
machines += [[(*a, s, 40), (*b, z, 80), (7, 0, 24, 90)] for a in kinds for b in kinds for s, z in ((16, 16), (16, 80), (80, 24))]
machines += [[(*k, 40, 100)] * n for k in kinds for n in (2, 8)]
class Dataset:
    lengths = [3, 1, 2]
    def __len__(self): return 3
loaders = []
def loader(dataset, **k): loaders.append({n: v for n, v in k.items() if n not in ("collate_fn", "sampler")} | {"pad": k["collate_fn"].keywords["pad_to_multiple_of"], "sampler": k["sampler"] is not None})
c.DataLoader = loader
def look(name):
    run = r.configure_torch_runtime()
    args = dict(t.build_training_args("out", run))
    if not args["gradient_checkpointing"]: args.pop("gradient_checkpointing_kwargs", None)
    if args.pop("torch_compile_backend", "inductor") != "inductor": raise SystemExit("backend")
    args.setdefault("torch_compile_mode", None); args.pop("label_names", None)
    if args["dataloader_prefetch_factor"] is None: args["dataloader_prefetch_factor"] = 2
    size = getattr(run, "batch_size", None) or run.per_device_train_batch_size
    loaders.clear()
    more = {"batch_size": size} if "batch_size" in inspect.signature(c.build_clt_dataloader).parameters else {}
    c.build_clt_dataloader(Dataset(), runtime=run, training=True, **more); c.build_clt_dataloader(Dataset(), runtime=run, training=False, **more)
    for l in loaders: l["prefetch_factor"] = l["prefetch_factor"] or 2
    if hasattr(c, "_default_activation_batch_tokens"): tokens = c._default_activation_batch_tokens(run)
    else: tokens = 512 if run.device.type == "mps" else 256 * 2 ** c.bisect((8, 14, 24, 48, 80), run.memory)
    amp = run.autocast()
    out[name] = {"device": str(run.device), "args": args, "loaders": list(loaders), "tokens": tokens, "amp": [str(amp.fast_dtype) if amp._enabled else "off", amp._enabled], "set": list(chosen)}
real = {n: getattr(torch.cuda, n) for n in ("is_available", "device_count", "get_device_properties", "set_device")}
torch.cuda.is_bf16_supported = lambda *a, **k: True
os.cpu_count = lambda: 48
torch.autocast.__init__ = (lambda old: lambda self, device_type, dtype=None, enabled=True, **k: (setattr(self, "fast_dtype", dtype), setattr(self, "_enabled", enabled), None)[2])(torch.autocast.__init__)
for gpus in machines:
    # One process on unlike GPUs took the best one and now takes the first.
    for rank in ([None] if len(set(gpus)) == 1 else []) + ([0, len(gpus) - 1] if len(gpus) > 1 else []):
        chosen = []
        os.environ.pop("WORLD_SIZE", None); os.environ.pop("LOCAL_RANK", None)
        if rank is not None: os.environ.update(WORLD_SIZE=str(len(gpus)), LOCAL_RANK=str(rank))
        torch.cuda.is_available = lambda: True
        torch.cuda.device_count = lambda: len(gpus)
        torch.cuda.get_device_properties = lambda i: N(major=gpus[torch.device(i).index if not isinstance(i, int) else i][0], minor=gpus[torch.device(i).index if not isinstance(i, int) else i][1], total_memory=int(gpus[torch.device(i).index if not isinstance(i, int) else i][2] * G), multi_processor_count=gpus[torch.device(i).index if not isinstance(i, int) else i][3], name="gpu")
        torch.cuda.set_device = chosen.append
        look(f"{gpus} rank {rank}")
os.environ.pop("WORLD_SIZE", None); os.environ.pop("LOCAL_RANK", None); torch.cuda.is_available = lambda: False; chosen = []
for mps in (True, False):
    torch.backends.mps.is_available = lambda: mps
    look(f"no CUDA, mps {mps}")
print("RESULT" + json.dumps(out, default=str, sort_keys=True))
'''

results = []
for root in sys.argv[1:3]:
    root = Path(root).resolve()
    done = subprocess.run([sys.executable, "-c", ONE], cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True)
    line = [l for l in done.stdout.splitlines() if l.startswith("RESULT")]
    if not line: print(done.stdout[-2000:], done.stderr[-4000:]); sys.exit(1)
    results.append(json.loads(line[0][6:]))
old, new = results
assert old.keys() == new.keys() and len(old) > 200
def flat(x, at=""):
    return {k: v for n, y in (x.items() if isinstance(x, dict) else enumerate(x)) for k, v in flat(y, f"{at}/{n}").items()} if isinstance(x, (dict, list)) and x else {at: x}
same = [k for k in old if old[k] == new[k]]
kinds = {}
for k in old:
    a, b = flat(old[k]), flat(new[k])
    for f in a.keys() | b.keys():
        if a.get(f, "absent") != b.get(f, "absent"): kinds.setdefault((f, str(a.get(f, "absent")), str(b.get(f, "absent"))), []).append(k)
print(len(old), "made-up machines,", len(same), "the same; distinct outcomes", len({json.dumps(v, sort_keys=True) for v in new.values()}))
for (field, a, b), where in sorted(kinds.items()): print(f"DIFFERENT {field}: {a} -> {b} on {len(where)} machines, such as {where[0]}")
# One process on several equal GPUs had DataParallel, and with it more loading workers.
expected = {"/args/dataloader_num_workers", "/loaders/0/num_workers", "/loaders/1/num_workers"}
bad = [k for k in kinds if k[0] not in expected or not all(w.endswith("rank None") for w in kinds[k])]
print("RUNTIME", "failed" if bad else "passed"); sys.exit(bool(bad))
