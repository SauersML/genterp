"""Train a Cross-Layer Transcoder on a frozen Genterp checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers.trainer_pt_utils import LengthGroupedSampler

from genterp.data import CohortDataset, EventStore, collate
from genterp.progress import ProgressLogger, count_parameters
from genterp.runtime import GIB, TorchRuntime, accelerator_label, configure_torch_runtime, move_batch_to_device
from genterp.train import (
    GenterpForCausalLM,
    atomic_write_json,
    ensure_loaded_ancestors,
    final_model_path,
    tensor_core_padding_multiple,
)
from genterp.transcoder import CLTConfig, CrossLayerTranscoder, harvest_transcoder_acts, unwrap_genterp_model

CLT_FINAL_POINTER_FILE = "final_clt.json"
CLT_CONFIG_FILE = "clt_config.json"
CLT_STATE_FILE = "clt_state.pt"
CLT_TRAINING_STATE_FILE = "clt_training_state.json"
CLT_ARTIFACT_RE = re.compile(r"^(?:checkpoint|final)-(\d+)-[0-9a-f]+$")
DEFAULT_STEPS = 10_000
DEFAULT_EVAL_EVERY = 250
DEFAULT_SAVE_EVERY = 1_000


@dataclass(frozen=True)
class CLTTrainingConfig:
    steps: int = DEFAULT_STEPS
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    activation_batch_tokens: int = 8192
    subject_batch_size: int = 1
    eval_every: int = DEFAULT_EVAL_EVERY
    save_every: int = DEFAULT_SAVE_EVERY
    log_every: int = 10
    eval_batches: int = 8
    max_events: int = 4096
    seed: int = 0

    def __post_init__(self) -> None:
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        for name, value in asdict(self).items():
            if name not in ("weight_decay", "seed") and value <= 0:
                raise ValueError(f"{name} must be > 0")


def _autocast_dtype(runtime: TorchRuntime) -> torch.dtype | None:
    if runtime.bf16:
        return torch.bfloat16
    if runtime.fp16:
        return torch.float16
    return None


def _autocast_context(runtime: TorchRuntime) -> torch.autocast:
    dtype = _autocast_dtype(runtime)
    return torch.autocast(device_type=runtime.device.type, dtype=dtype, enabled=dtype is not None)


def iter_activation_chunks(
    pre_mlp: torch.Tensor,
    mlp_out: torch.Tensor,
    *,
    chunk_tokens: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield bounded token chunks from harvested CLT activations."""
    if pre_mlp.shape != mlp_out.shape:
        raise ValueError(f"pre_mlp and mlp_out shapes differ: {tuple(pre_mlp.shape)} vs {tuple(mlp_out.shape)}")
    if pre_mlp.ndim != 3:
        raise ValueError("pre_mlp and mlp_out must have shape (tokens, layers, dim)")
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be > 0")
    n_tokens = pre_mlp.shape[0]
    if n_tokens == 0:
        return
    if shuffle:
        order = torch.randperm(n_tokens, generator=generator).to(pre_mlp.device)
        pre_mlp = pre_mlp.index_select(0, order)
        mlp_out = mlp_out.index_select(0, order)
    for start in range(0, n_tokens, chunk_tokens):
        stop = min(start + chunk_tokens, n_tokens)
        yield pre_mlp[start:stop], mlp_out[start:stop]


def build_clt_dataloader(
    dataset: CohortDataset,
    *,
    batch_size: int,
    runtime: TorchRuntime,
    training: bool,
) -> DataLoader:
    sampler = LengthGroupedSampler(batch_size, lengths=dataset.lengths) if training else None
    workers = runtime.dataloader_num_workers
    pad_to_multiple_of = tensor_core_padding_multiple(runtime)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "collate_fn": partial(collate, pad_to_multiple_of=pad_to_multiple_of),
        "num_workers": workers,
        "pin_memory": runtime.dataloader_pin_memory,
        "persistent_workers": workers > 0,
        "sampler": sampler,
        "drop_last": training,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = runtime.dataloader_prefetch_factor
    return DataLoader(dataset, **kwargs)


def _clt_optimizer_param_groups(
    clt: CrossLayerTranscoder,
    *,
    weight_decay: float,
) -> list[dict[str, object]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in clt.named_parameters():
        if not param.requires_grad:
            continue
        if name == "log_threshold" or name.endswith("_bias") or param.ndim < 2:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _grad_scaler(runtime: TorchRuntime) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=runtime.device.type == "cuda" and runtime.fp16)


@torch.no_grad()
def evaluate_clt(
    base_model: torch.nn.Module,
    clt: CrossLayerTranscoder,
    dataloader: Iterable[dict[str, torch.Tensor]],
    *,
    runtime: TorchRuntime,
    activation_batch_tokens: int,
    max_batches: int,
) -> dict[str, float]:
    clt_was_training = clt.training
    clt.eval()
    totals = dict.fromkeys(("loss", "recon", "sparsity", "n_active"), 0.0)
    chunks = 0
    try:
        for batch in islice(dataloader, max_batches):
            batch = move_batch_to_device(batch, runtime.device)
            with _autocast_context(runtime):
                pre_mlp, mlp_out = harvest_transcoder_acts(base_model, batch)
                for pre_chunk, target_chunk in iter_activation_chunks(
                    pre_mlp,
                    mlp_out,
                    chunk_tokens=activation_batch_tokens,
                    shuffle=False,
                ):
                    metrics = clt.loss(pre_chunk, target_chunk)
                    for key in totals:
                        totals[key] += float(metrics[key])
                    chunks += 1
    finally:
        clt.train(clt_was_training)
    if chunks == 0:
        raise ValueError("evaluation produced no activation chunks")
    return {**{key: total / chunks for key, total in totals.items()}, "chunks": float(chunks)}


def save_clt_artifact(
    clt: CrossLayerTranscoder,
    output_dir: str | Path,
    *,
    step: int,
    training_cfg: CLTTrainingConfig,
    runtime: TorchRuntime,
    metrics: dict[str, float] | None,
    final: bool,
) -> Path:
    output_dir = Path(output_dir)
    artifact_dir = output_dir / f"{'final' if final else 'checkpoint'}-{step}-{uuid.uuid4().hex[:12]}"
    tmp_dir = output_dir / f".{artifact_dir.name}.tmp"
    tmp_dir.mkdir(parents=True)
    atomic_write_json(tmp_dir / CLT_CONFIG_FILE, asdict(clt.cfg))
    torch.save(clt.state_dict(), tmp_dir / CLT_STATE_FILE)
    state = {
        "step": step,
        "training_config": asdict(training_cfg),
        "runtime": {
            "device_type": runtime.device.type,
            "device_index": runtime.device.index,
            "precision": "bf16" if runtime.bf16 else "fp16" if runtime.fp16 else "fp32",
        },
        "metrics": metrics or {},
    }
    atomic_write_json(tmp_dir / CLT_TRAINING_STATE_FILE, state)
    tmp_dir.replace(artifact_dir)
    if final:
        atomic_write_json(output_dir / CLT_FINAL_POINTER_FILE, {"path": artifact_dir.name})
    return artifact_dir


def load_clt_artifact(path: str | Path, *, map_location: torch.device | str = "cpu") -> CrossLayerTranscoder:
    path = Path(path)
    cfg = CLTConfig(**json.loads((path / CLT_CONFIG_FILE).read_text()))
    clt = CrossLayerTranscoder(cfg)
    state = torch.load(path / CLT_STATE_FILE, map_location=map_location, weights_only=True)
    clt.load_state_dict(state)
    return clt


def _clt_artifact_step(path: Path) -> int:
    return int(CLT_ARTIFACT_RE.match(path.name).group(1))


def _valid_clt_artifacts(output_dir: Path) -> list[Path]:
    if not output_dir.is_dir():
        return []
    return [
        path
        for path in output_dir.iterdir()
        if path.is_dir()
        and CLT_ARTIFACT_RE.match(path.name)
        and (path / CLT_CONFIG_FILE).is_file()
        and (path / CLT_STATE_FILE).is_file()
        and (path / CLT_TRAINING_STATE_FILE).is_file()
    ]


def latest_clt_artifact(output_dir: str | Path) -> Path | None:
    artifacts = _valid_clt_artifacts(Path(output_dir))
    if not artifacts:
        return None
    return max(artifacts, key=lambda path: (_clt_artifact_step(path), path.stat().st_mtime_ns))


def warm_start_clt_from_latest(
    clt: CrossLayerTranscoder,
    output_dir: str | Path,
    *,
    runtime: TorchRuntime,
) -> Path | None:
    artifact = latest_clt_artifact(output_dir)
    if artifact is None:
        return None
    loaded = load_clt_artifact(artifact, map_location=runtime.device)
    if loaded.cfg != clt.cfg:
        raise ValueError(
            f"latest CLT artifact config at {artifact} does not match requested config; "
            f"artifact={loaded.cfg!r} requested={clt.cfg!r}"
        )
    clt.load_state_dict(loaded.state_dict())
    return artifact


def _write_clt_metrics_row(metrics_dir: Path | None, row: dict[str, float | int | str]) -> None:
    """Append a JSON row to <metrics_dir>/clt_metrics.jsonl. No-op when dir is None."""
    if metrics_dir is None:
        return
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "clt_metrics.jsonl").open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def train_clt(
    base_model: torch.nn.Module,
    clt: CrossLayerTranscoder,
    train_dataloader: Iterable[dict[str, torch.Tensor]],
    eval_dataloader: Iterable[dict[str, torch.Tensor]] | None,
    *,
    runtime: TorchRuntime,
    training_cfg: CLTTrainingConfig,
    output_dir: str | Path | None = None,
    start_step: int = 0,
) -> dict[str, float]:
    if start_step < 0:
        raise ValueError("start_step must be >= 0")
    target_step = start_step + training_cfg.steps
    logger = ProgressLogger("clt_train")
    torch.manual_seed(training_cfg.seed)

    base = unwrap_genterp_model(base_model)
    base.eval()
    for param in base.parameters():
        param.requires_grad_(False)

    clt.train()
    opt = torch.optim.AdamW(
        _clt_optimizer_param_groups(clt, weight_decay=training_cfg.weight_decay),
        lr=training_cfg.learning_rate,
    )
    scaler = _grad_scaler(runtime)
    generator = torch.Generator()
    generator.manual_seed(training_cfg.seed)

    def activation_chunks() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            had_batch = False
            for batch in train_dataloader:
                had_batch = True
                batch = move_batch_to_device(batch, runtime.device)
                with _autocast_context(runtime):
                    pre_mlp, mlp_out = harvest_transcoder_acts(base, batch)
                yield from iter_activation_chunks(
                    pre_mlp,
                    mlp_out,
                    chunk_tokens=training_cfg.activation_batch_tokens,
                    shuffle=True,
                    generator=generator,
                )
            if not had_batch:
                raise ValueError("training dataloader produced no batches")

    last_metrics: dict[str, float] = {}
    metrics_output_dir = Path(output_dir) if output_dir is not None else None
    save = partial(save_clt_artifact, clt, output_dir, training_cfg=training_cfg, runtime=runtime)
    steps = islice(activation_chunks(), training_cfg.steps)
    for step, (pre_chunk, target_chunk) in enumerate(steps, start=start_step + 1):
        opt.zero_grad(set_to_none=True)
        with _autocast_context(runtime):
            metrics = clt.loss(pre_chunk, target_chunk)
        scaler.scale(metrics["loss"]).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(clt.parameters(), training_cfg.grad_clip_norm)
        scaler.step(opt)
        scaler.update()

        last_metrics = {key: float(metrics[key].detach()) for key in ("loss", "recon", "sparsity", "n_active")}
        last_metrics["grad_norm"] = float(grad_norm)
        _write_clt_metrics_row(metrics_output_dir, {"kind": "train", "step": step, **last_metrics})
        if step == start_step + 1 or step % training_cfg.log_every == 0 or step == target_step:
            logger.log(f"step {step:,}/{target_step:,}", " ".join(f"{k}={v:.5g}" for k, v in last_metrics.items()))

        if eval_dataloader is not None and step % training_cfg.eval_every == 0:
            eval_metrics = evaluate_clt(
                base,
                clt,
                eval_dataloader,
                runtime=runtime,
                activation_batch_tokens=training_cfg.activation_batch_tokens,
                max_batches=training_cfg.eval_batches,
            )
            eval_metrics = {f"eval_{key}": value for key, value in eval_metrics.items()}
            last_metrics.update(eval_metrics)
            _write_clt_metrics_row(metrics_output_dir, {"kind": "eval", "step": step, **eval_metrics})
            logger.log("evaluation", " ".join(f"{k}={v:.5g}" for k, v in eval_metrics.items()))

        if output_dir is not None and step % training_cfg.save_every == 0:
            save(step=step, metrics=last_metrics, final=False)

    if output_dir is not None:
        last_metrics["artifact_dir"] = str(save(step=target_step, metrics=last_metrics, final=True))
    return last_metrics


def _cuda_total_memory(runtime: TorchRuntime) -> int | None:
    if runtime.device.type != "cuda":
        return None
    try:
        return int(torch.cuda.get_device_properties(runtime.device).total_memory)
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return None


def _default_activation_batch_tokens(runtime: TorchRuntime) -> int:
    if runtime.device.type == "cuda":
        total_memory = _cuda_total_memory(runtime)
        if total_memory is None or total_memory < 8 * GIB:
            return 256
        if total_memory < 14 * GIB:
            return 512
        if total_memory < 24 * GIB:
            return 1024
        if total_memory < 48 * GIB:
            return 2048
        if total_memory < 80 * GIB:
            return 4096
        return 8192
    if runtime.device.type == "mps":
        return 512
    return 256


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CLT on a frozen Genterp checkpoint.")
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Load from ~/genterp/runs-tiny/ and use the tiny CLT preset. Pair with "
        "`scripts.aou_etl --tiny` + `genterp.train --tiny`.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    setup = ProgressLogger("clt_setup")

    runtime = configure_torch_runtime()
    setup.log("configure torch runtime", f"accelerator={accelerator_label(runtime)}")

    data_dir = Path.home() / "genterp" / "etl"
    runs_dir = Path.home() / "genterp" / ("runs-tiny" if args.tiny else "runs")
    output_dir = runs_dir / "clt"

    resolved = final_model_path(runs_dir)
    if resolved is None:
        raise FileNotFoundError(
            f"no Genterp final checkpoint under {runs_dir}; run `python -m genterp.train"
            f"{' --tiny' if args.tiny else ''}` first"
        )
    model_dir = Path(resolved)

    model = GenterpForCausalLM.from_pretrained(model_dir).to(runtime.device)
    ancestor_source = ensure_loaded_ancestors(model, data_dir)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    base = unwrap_genterp_model(model)
    setup.log(
        "load frozen Genterp model",
        f"path={model_dir} layers={base.cfg.n_layers} dim={base.cfg.dim} params={count_parameters(model):,} "
        f"ancestors={ancestor_source}",
    )

    event_store = EventStore.from_parquet(data_dir / "events.parquet")
    train_dataset = CohortDataset(
        data_dir,
        split="train",
        events=event_store,
        window_policy="mixed",
        mixed_tail_weight=0.35,
        max_windows_per_subject=8,
        same_time_shuffle=True,
        event_drop_prob=0.02,
    )
    eval_dataset = CohortDataset(data_dir, split="validation", events=event_store, window_policy="last")
    setup.log("build CLT datasets", f"train={len(train_dataset):,} eval={len(eval_dataset):,}")

    subject_batch_size = runtime.per_device_train_batch_size
    activation_batch_tokens = _default_activation_batch_tokens(runtime)
    training_cfg = CLTTrainingConfig(
        steps=500 if args.tiny else DEFAULT_STEPS,
        activation_batch_tokens=activation_batch_tokens,
        subject_batch_size=subject_batch_size,
    )

    train_loader = build_clt_dataloader(train_dataset, batch_size=subject_batch_size, runtime=runtime, training=True)
    eval_loader = build_clt_dataloader(eval_dataset, batch_size=subject_batch_size, runtime=runtime, training=False)

    n_features = 256 if args.tiny else 8192
    off_diagonal_rank = 4 if args.tiny else 32
    clt_cfg = CLTConfig(
        n_layers=base.cfg.n_layers,
        dim=base.cfg.dim,
        n_features=n_features,
        off_diagonal_rank=off_diagonal_rank,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    clt = CrossLayerTranscoder(clt_cfg).to(runtime.device)
    warm_start_artifact = warm_start_clt_from_latest(clt, output_dir, runtime=runtime)
    start_step = _clt_artifact_step(warm_start_artifact) if warm_start_artifact is not None else 0
    warm_start_detail = f" warm_start={warm_start_artifact.name} start_step={start_step:,}" if warm_start_artifact else ""
    setup.log("initialize CLT", f"params={count_parameters(clt):,}{warm_start_detail}")

    metrics = train_clt(
        model,
        clt,
        train_loader,
        eval_loader,
        runtime=runtime,
        training_cfg=training_cfg,
        output_dir=output_dir,
        start_step=start_step,
    )
    setup.log(
        "train CLT",
        f"loss={metrics.get('loss', float('nan')):.5g} recon={metrics.get('recon', float('nan')):.5g} "
        f"artifact={metrics.get('artifact_dir')}",
    )


if __name__ == "__main__":
    main()
