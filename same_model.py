"""Is the model that from_pretrained gives the saved one?"""
import sys, tempfile, torch
sys.path.insert(0, sys.argv[1])
import genterp.train as t; from dataclasses import asdict; from genterp.modeling import GenterpConfig
torch.manual_seed(1); junk = [torch.rand(n) for n in range(1, 4000)]; del junk
cfg = GenterpConfig(n_atoms=50, dim=32, n_heads=2, n_layers=2)
model = t.GenterpForCausalLM(t.GenterpHFConfig(genterp_cfg=asdict(cfg)))
with tempfile.TemporaryDirectory() as d:
    model.save_pretrained(d); loaded = t.GenterpForCausalLM.from_pretrained(d)
for kind in ("named_parameters", "named_buffers"):
    a, b = dict(getattr(model, kind)()), dict(getattr(loaded, kind)())
    for name in a:
        if not torch.equal(a[name], b[name]): print("DIFFERENT", name, a[name].flatten()[:4].tolist(), b[name].flatten()[:4].tolist())
print(t.__file__, "compared")
