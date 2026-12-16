"""End-to-end demo: build a small Genterp, train 100 steps on synthetic batches with joint marked-TPP loss."""

from __future__ import annotations

import torch

from genterp import Genterp, GenterpConfig
from genterp._synthetic import make_batch
from genterp.progress import ProgressLogger, count_parameters
from genterp.runtime import configure_torch_runtime, move_batch_to_device


def main() -> None:
    logger = ProgressLogger("demo")
    runtime = configure_torch_runtime()
    torch.manual_seed(0)
    n_atoms = 512
    cfg = GenterpConfig(n_atoms=n_atoms, dim=128, n_heads=4, n_layers=4, n_static_blocks=2, k_static_summary=8)
    model = Genterp(cfg).to(runtime.device)

    # Half of the atoms carry a value.
    has_mag = torch.zeros(n_atoms, dtype=torch.bool)
    has_mag[torch.randperm(n_atoms)[: n_atoms // 2]] = True
    has_mag[0] = False
    model.value_mod.set_stats(torch.zeros(n_atoms), torch.ones(n_atoms), has_mag)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95))
    scaler = runtime.grad_scaler()
    batch = make_batch(B=max(4, runtime.batch_size), M=4, T=24, n_atoms=n_atoms, seed=0)
    batch = move_batch_to_device(batch, runtime.device)
    logger.log("model ready", f"device={runtime} params={count_parameters(model):,}")

    for step in range(1, 101):
        with runtime.autocast():
            ld = model.loss(**batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(ld["loss"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        logger.log(
            f"step {step}/100",
            f"loss={ld['loss'].item():.4f} time={ld['time_nll'].item():.4f} "
            f"mark={ld['mark_nll'].item():.4f} value={ld['value_nll'].item():.4f}",
        )


if __name__ == "__main__":
    main()
