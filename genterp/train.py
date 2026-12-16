"""Train Genterp on AoU OMOP."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from functools import partial
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from genterp.eval_cindex import CindexCohort

import numpy as np
import psutil
import torch
import transformers
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset
from transformers import trainer as hf_trainer
from transformers.trainer_pt_utils import LengthGroupedSampler

from genterp.data import AtomVocab, CohortDataset, EventStore, collate
from genterp.modeling import Genterp, GenterpConfig
from genterp.progress import ProgressLogger, count_parameters, install_crash_diagnostics
from genterp.runtime import TorchRuntime, accelerator_label, configure_torch_runtime
from genterp.vocab import validate_atom_registry

RUNTIME_STATE_FILE = "genterp_runtime.json"
FINAL_POINTER_FILE = "final_checkpoint.json"
ANCESTORS_FILE = "ancestors.npz"
ATOM_REGISTRY_FILE = "atom_registry.json"
CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


def _zero_non_finite(tensors: Iterable[tuple[str, torch.Tensor]], source: str) -> None:
    """Zero NaN and infinite entries in place and say where they were."""
    repaired = []
    with torch.no_grad():
        for name, tensor in tensors:
            if not torch.is_floating_point(tensor):
                continue
            bad = ~torch.isfinite(tensor)
            if bad.any():
                repaired.append((name, int(bad.sum())))
                tensor.masked_fill_(bad, 0.0)
    if repaired:
        total = sum(count for _, count in repaired)
        named = ", ".join(f"{name}({count})" for name, count in repaired[:5])
        more = f", +{len(repaired) - 5} more" if len(repaired) > 5 else ""
        print(f"[{source}] zeroed {total:,} NaN/Inf entries in {len(repaired)} tensors: {named}{more}", flush=True)


# At 50K steps the loss was still dropping fast.
MAX_STEPS = 200_000
# A short warmup under mixed precision has caused loss spikes that end a run.
WARMUP_STEPS = max(MAX_STEPS // 100, 500)
WSD_DECAY_STEPS = MAX_STEPS // 10
LOGGING_STEPS = 50
EVAL_STEPS = 2_000
SAVE_STEPS = 2_000
SAVE_TOTAL_LIMIT = 3
# The full ~12K cohort is too slow to score every EVAL_STEPS.
EVAL_SUBSAMPLE_SIZE = 1024
EVAL_SUBSAMPLE_SEED = 0
# C-index precision depends on events, not subjects: 8192 people give about 80
# events for a 1% disease. The standalone evals score the full cohort.
CINDEX_MAX_SUBJECTS_IN_LOOP = 8192
# Above 0, the mark projection also scores the atoms of the next time group as a set.
BAG_LOSS_WEIGHT = 0.0
BAG_LOSS_NEGATIVES = 256


class GenterpHFConfig(transformers.PretrainedConfig):
    model_type = "genterp"

    def __init__(self, **kwargs):
        self.genterp_cfg: dict = kwargs.pop("genterp_cfg", {})
        super().__init__(**kwargs)


class _LengthAwareSubset(Subset):
    """Subset that exposes ``.lengths`` so ``LengthGroupedSampler`` keeps working."""

    def __init__(self, dataset: Dataset, indices: list[int]):
        super().__init__(dataset, indices)
        parent_lengths = getattr(dataset, "lengths", None)
        if parent_lengths is not None:
            self.lengths = np.asarray(parent_lengths, dtype=np.int64)[indices]


class GenterpForCausalLM(transformers.PreTrainedModel):
    config_class = GenterpHFConfig
    main_input_name = "event_atoms"
    supports_gradient_checkpointing = True
    # tpp.mark_out shares storage with the atom embedding (input/output weight tie).
    # transformers 5.x expects a dict mapping tied → source so save_pretrained can
    # dedup on disk and re-tie on load.
    _tied_weights_keys = {"model.tpp.mark_out.weight": "model.embed.embedding.weight"}
    all_tied_weights_keys = _tied_weights_keys
    _vocab_axis_keys = {
        "model.embed.embedding.weight",
        "model.tpp.mark_out.weight",
        "model.value_mod.value_mu",
        "model.value_mod.value_sigma",
        "model.value_mod.atom_has_mag",
    }

    def __init__(self, config: GenterpHFConfig):
        super().__init__(config)
        self.model = Genterp(GenterpConfig(**config.genterp_cfg))
        self._atom_id_remap: list[tuple[int, int]] | None = None
        self._atom_id_remap_summary = ""

    def configure_atom_registry_remap(
        self,
        checkpoint_registry: dict[str, int] | None,
        current_registry: dict[str, int] | None,
    ) -> None:
        """Tell ``load_state_dict`` how to map vocab rows by canonical atom code."""
        self._atom_id_remap = None
        self._atom_id_remap_summary = ""
        if checkpoint_registry is None or current_registry is None:
            return
        validate_atom_registry(checkpoint_registry)
        validate_atom_registry(current_registry)
        if checkpoint_registry == current_registry:
            return
        shared_codes = sorted(set(checkpoint_registry) & set(current_registry))
        remap = [(0, 0)]
        remap.extend((checkpoint_registry[code], current_registry[code]) for code in shared_codes)
        self._atom_id_remap = remap
        self._atom_id_remap_summary = (
            f"shared_codes={len(shared_codes):,} "
            f"ckpt_atoms={len(checkpoint_registry):,} current_atoms={len(current_registry):,}"
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> GenterpForCausalLM:
        """Build the model, then load its weights.

        The inherited method builds it without memory and fills in what the file
        has. The rotary and time frequencies are not in the file, so they would be
        whatever the memory held.
        """
        model = cls(GenterpHFConfig.from_pretrained(path))
        load_model_state_from_dir(model, path)
        return model.eval()

    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.model.loss(**batch)

    def _sync_config_from_model(self) -> None:
        self.model.cfg.n_ancestor_cols = int(self.model.embed.ancestor_ids.shape[1])
        self.config.genterp_cfg = asdict(self.model.cfg)

    def save_pretrained(self, *args, **kwargs) -> None:
        self._sync_config_from_model()
        return super().save_pretrained(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Warm-load vocab-shaped tensors by canonical atom code, never prefix order."""
        embed = self.model.embed
        ancestor_key = "model.embed.ancestor_ids"
        saved = state_dict.get(ancestor_key)
        # Otherwise its rows are those of other atoms, and the current table stays.
        if (
            saved is not None
            and self._atom_id_remap is None
            and saved.shape[0] == embed.embedding.num_embeddings
            and (saved.numel() == 0 or int(saved.max()) < embed.ancestor_embedding.num_embeddings)
        ):
            embed.set_ancestor_ids(saved)

        own = super().state_dict()
        actions: list[str] = []
        filtered: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            own_v = own.get(k)
            if k == ancestor_key:
                continue
            if own_v is None:
                filtered[k] = v
                continue
            by_atom = k in self._vocab_axis_keys
            same_columns = v.ndim == own_v.ndim and v.shape[1:] == own_v.shape[1:]
            if by_atom and same_columns and self._atom_id_remap is not None:
                rows = [(old, new) for old, new in self._atom_id_remap if old < v.shape[0] and new < own_v.shape[0]]
                old_ids, new_ids = map(list, zip(*rows, strict=True))
                filtered[k] = own_v.detach().clone()
                filtered[k][new_ids] = v[old_ids].to(own_v)
                action = f"registry-remapped[rows={len(rows)}]"
            elif v.shape == own_v.shape:
                filtered[k] = v
                continue
            elif by_atom:
                action = "dropped (no atom registry remap)"
            elif same_columns:
                n = min(v.shape[0], own_v.shape[0])
                filtered[k] = own_v.detach().clone()
                filtered[k][:n] = v[:n].to(own_v)
                action = f"prefix-copied[:n={n}]"
            else:
                action = "dropped (incompatible)"
            actions.append(f"{k} ckpt{tuple(v.shape)}→cur{tuple(own_v.shape)} [{action}]")
        filtered[ancestor_key] = own[ancestor_key].detach().clone()
        if actions:
            preview = ", ".join(actions[:5])
            if len(actions) > 5:
                preview += f", +{len(actions) - 5} more"
            print(f"[warm-start] handled {len(actions)} shape-mismatched param(s): {preview}")
            if self._atom_id_remap_summary:
                print(f"[warm-start] atom registry remap: {self._atom_id_remap_summary}")
        load_result = super().load_state_dict(
            filtered,
            strict=False if actions else strict,
            assign=assign,
        )
        # A NaN weight row poisons every input that reads it, so repair
        # checkpoints written after a bad optimizer step.
        _zero_non_finite(chain(self.named_parameters(), self.named_buffers()), "loaded weights")
        return load_result


class RuntimeStateCallback(transformers.TrainerCallback):
    def __init__(self, runtime: TorchRuntime, atom_registry: dict[str, int] | None = None):
        self.runtime = runtime
        self.atom_registry = atom_registry

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        write_atom_registry_snapshot(checkpoint_dir, self.atom_registry)
        write_runtime_state(checkpoint_dir, self.runtime)  # Last, as it marks a complete checkpoint.


class VerboseTrainerProgressCallback(transformers.TrainerCallback):
    """Log to stdout with timestamps. Eval metrics come through ``on_log`` too."""

    def __init__(self) -> None:
        self.logger = ProgressLogger("trainer")

    def on_train_begin(self, args, state, control, **kwargs):
        self.logger.log(
            "training loop begins",
            f"step={state.global_step:,}/{state.max_steps:,} batch_per_device={args.per_device_train_batch_size} "
            f"grad_accum={args.gradient_accumulation_steps} logging_steps={args.logging_steps} "
            f"save_steps={args.save_steps} eval_steps={args.eval_steps}",
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        metrics = ", ".join(f"{key}={value}" for key, value in (logs or {}).items())
        self.logger.log(f"step {state.global_step:,}/{state.max_steps:,}", metrics)

    def on_save(self, args, state, control, **kwargs):
        self.logger.log("checkpoint saved", f"checkpoint-{state.global_step}")

    def on_train_end(self, args, state, control, **kwargs):
        self.logger.log("training loop ends", f"global_step={state.global_step:,}")


def _limit_dataloader_worker_threads() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    torch.set_num_threads(1)


def _seed_and_limit_train_worker(worker_id: int, *, num_workers: int, rank: int) -> None:
    _limit_dataloader_worker_threads()
    hf_trainer.seed_worker(worker_id, num_workers=num_workers, rank=rank)


def _limit_eval_worker(worker_id: int) -> None:
    del worker_id
    _limit_dataloader_worker_threads()


class GenterpTrainer(transformers.Trainer):
    def __init__(
        self,
        *args,
        runtime: TorchRuntime | None = None,
        reset_training_state_on_resume: bool = False,
        cindex_cohort: CindexCohort | None = None,
        **kwargs,
    ):
        self.runtime = runtime
        self.reset_training_state_on_resume = reset_training_state_on_resume
        # Loss components per step, which `log()` averages and clears.
        self._loss_accum_train: dict[str, list[torch.Tensor]] = {}
        self._loss_accum_eval: dict[str, list[torch.Tensor]] = {}
        # Subject group -> (sum of mean losses, subjects), for the worst-group eval loss.
        self._group_eval_accum: dict[str, tuple[float, float]] = {}
        # Scored at every eval, so its curve is in trainer_state.json beside eval_loss.
        self._cindex_cohort = cindex_cohort
        super().__init__(*args, **kwargs)
        if runtime is not None and runtime.device.type == "cuda" and not runtime.use_data_parallel:
            self.args._n_gpu = 1

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Zero non-finite gradient entries before the trainer clips.

        One bad entry makes the global norm NaN, and clipping would then write
        NaN into every parameter.
        """
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        grads = ((name, p.grad) for name, p in model.named_parameters() if p.grad is not None)
        _zero_non_finite(grads, f"gradients at step {self.state.global_step}")
        return loss

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False, **kwargs):
        """Return the loss and keep its components for `log()`."""
        distributed = isinstance(
            getattr(model, "_orig_mod", model),
            (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel),
        )
        # Distributed wrappers only synchronize gradients (or scatter the
        # batch) when they are called, and they do not expose ``.loss``.
        ld = model(**inputs) if distributed else model.model.loss(**inputs)
        if not model.training:
            self._record_group_stratified(inputs, ld)
        bucket = self._loss_accum_train if model.training else self._loss_accum_eval
        for key in (
            "time_nll",
            "mark_nll",
            "value_nll",
            "value_nll_max",
            "value_z_abs_max",
            "value_z_clipped",
            "censor_nll",
            "n_real",
            "n_censor",
            "n_mag",
            "n_subject",
        ):
            tensor = ld.get(key)
            if tensor is None:
                continue
            tensor = tensor.detach().float()
            # DataParallel returns one value per device.
            bucket.setdefault(key, []).append(tensor.max() if key.endswith("_max") else tensor.mean())
        loss = ld["loss"]
        if return_outputs:
            outputs = transformers.modeling_outputs.CausalLMOutput(loss=loss, logits=loss.detach().reshape(1))
            return loss, outputs
        return loss

    @staticmethod
    def _age_band(age_days: float) -> str:
        years = age_days / 365.25
        if years < 18.0:
            return "age_<18"
        if years < 40.0:
            return "age_18_40"
        if years < 65.0:
            return "age_40_65"
        if years < 80.0:
            return "age_65_80"
        return "age_80+"

    @staticmethod
    def _utilization_decile(n_events: int) -> str:
        if n_events <= 64:
            return "util_p0_64"
        if n_events <= 256:
            return "util_p64_256"
        if n_events <= 1024:
            return "util_p256_1024"
        if n_events <= 3000:
            return "util_p1024_3000"
        return "util_p3000+"

    def _record_group_stratified(self, inputs: Mapping[str, torch.Tensor], ld: Mapping[str, torch.Tensor]) -> None:
        """Bucket per-subject losses by sex, age at the last event, and number of events."""
        if "per_subject_time_sum" not in ld:
            return
        sums = ld["per_subject_time_sum"].detach().float().cpu()
        counts = ld["per_subject_real_count"].detach().float().cpu()
        last_ages = inputs["event_ages"].masked_fill(inputs["event_pad"], 0.0).amax(dim=1).tolist()
        for i, (sex, length) in enumerate(zip(inputs["sex"].tolist(), inputs["length"].tolist(), strict=True)):
            if counts[i] <= 0:
                continue
            mean_loss = float(sums[i] / counts[i])
            for group_key in (
                {0: "sex_female", 1: "sex_male"}.get(sex, "sex_unknown"),
                self._age_band(last_ages[i]),
                self._utilization_decile(length),
            ):
                loss_sum, n = self._group_eval_accum.get(group_key, (0.0, 0.0))
                self._group_eval_accum[group_key] = (loss_sum + mean_loss, n + 1.0)

    def _drain_group_eval(self, prefix: str = "eval_") -> dict[str, float]:
        out: dict[str, float] = {}
        for group_key, (loss_sum, n) in self._group_eval_accum.items():
            out[f"{prefix}group_{group_key}_time_nll"] = loss_sum / n
            out[f"{prefix}group_{group_key}_n"] = n
        if out:
            means = [loss_sum / n for loss_sum, n in self._group_eval_accum.values()]
            out[f"{prefix}worst_group_time_nll"] = float(np.nanmax(means))
        self._group_eval_accum.clear()
        return out

    def _drain_loss_bucket(self, bucket: dict[str, list[torch.Tensor]], prefix: str = "") -> dict[str, float]:
        out: dict[str, float] = {}
        for key, values in bucket.items():
            reducer = torch.max if key.endswith("_max") else torch.mean
            out[f"{prefix}{key}"] = float(reducer(torch.stack(values)))
        self._add_derived_metrics(out, prefix)
        bucket.clear()
        return out

    @staticmethod
    def _add_derived_metrics(logs: dict[str, float], prefix: str = "") -> None:
        n_subject = logs.get(f"{prefix}n_subject", 0.0)
        n_real = logs.get(f"{prefix}n_real", 0.0)
        n_censor = logs.get(f"{prefix}n_censor", 0.0)
        n_mag = logs.get(f"{prefix}n_mag", 0.0)
        n_clipped = logs.get(f"{prefix}value_z_clipped", 0.0)
        if n_subject > 0:
            logs[f"{prefix}real_per_subject"] = n_real / n_subject
            logs[f"{prefix}censor_per_subject"] = n_censor / n_subject
        if n_real > 0:
            logs[f"{prefix}mag_per_real"] = n_mag / n_real
        if n_mag > 0:
            logs[f"{prefix}value_z_clip_pct"] = 100.0 * n_clipped / n_mag

    def log(self, logs, *args, **kwargs):
        """Add the accumulated loss components to a train or eval log payload."""
        if any(k.startswith("eval_") for k in logs):
            logs.update(self._drain_loss_bucket(self._loss_accum_eval, prefix="eval_"))
            logs.update(self._drain_group_eval(prefix="eval_"))
        else:
            logs.update(self._drain_loss_bucket(self._loss_accum_train))
        return super().log(logs, *args, **kwargs)

    def _get_train_sampler(self, train_dataset=None) -> torch.utils.data.Sampler | None:
        train_dataset = self.train_dataset if train_dataset is None else train_dataset
        if (
            train_dataset is not None
            and self.args.train_sampling_strategy == "group_by_length"
            and hasattr(train_dataset, "lengths")
        ):
            batch_size = self.args.train_batch_size * self.args.gradient_accumulation_steps
            return LengthGroupedSampler(
                batch_size,
                lengths=train_dataset.lengths,
            )
        return super()._get_train_sampler(train_dataset)

    def _get_eval_sampler(self, eval_dataset) -> torch.utils.data.Sampler | None:
        """Give the sampler our lengths; it would look for them in an ``input_ids`` field we do not have."""
        if (
            eval_dataset is not None
            and self.args.train_sampling_strategy == "group_by_length"
            and hasattr(eval_dataset, "lengths")
        ):
            return LengthGroupedSampler(self.args.eval_batch_size, lengths=eval_dataset.lengths)
        return super()._get_eval_sampler(eval_dataset)

    def _get_dataloader(
        self,
        dataset: Dataset,
        description: str,
        batch_size: int,
        sampler_fn: Callable[[Dataset], torch.utils.data.Sampler] | None = None,
        is_training: bool = False,
        dataloader_key: str | None = None,
    ) -> DataLoader:
        data_collator = self.data_collator
        if hf_trainer.is_datasets_available() and isinstance(dataset, hf_trainer.datasets.Dataset):
            dataset = self._remove_unused_columns(dataset, description=description)
        else:
            data_collator = self._get_collator_with_removed_columns(self.data_collator, description=description)

        should_fork = torch.backends.mps.is_available() and self.args.dataloader_num_workers > 1
        worker_init_fn = None
        if self.args.dataloader_num_workers > 0:
            worker_init_fn = (
                partial(
                    _seed_and_limit_train_worker,
                    num_workers=self.args.dataloader_num_workers,
                    rank=self.args.process_index,
                )
                if is_training
                else _limit_eval_worker
            )

        # Each worker copies the events table (1.7GB even for the tiny cohort), so
        # eval workers that stayed alive between evals ran the machine out of memory.
        num_workers = self.args.dataloader_num_workers if is_training else min(2, self.args.dataloader_num_workers)
        persistent_workers = self.args.dataloader_persistent_workers if is_training else False

        dataloader_params = {
            "batch_size": batch_size,
            "collate_fn": data_collator,
            "num_workers": num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": persistent_workers,
            "multiprocessing_context": "fork" if should_fork else None,
            "worker_init_fn": worker_init_fn,
        }

        if not isinstance(dataset, IterableDataset):
            if sampler_fn is not None:
                dataloader_params["sampler"] = sampler_fn(dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        dataloader = self.accelerator.prepare(DataLoader(dataset, **dataloader_params))

        if dataloader_key is not None and self.args.dataloader_persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = dataloader
            else:
                self._eval_dataloaders = {dataloader_key: dataloader}

        return dataloader

    def _prepare_input(self, data: Any) -> Any:
        if isinstance(data, torch.Tensor):
            device = self.runtime.device if self.runtime is not None else self.args.device
            return data.to(device, non_blocking=device.type == "cuda")
        if isinstance(data, Mapping):
            return type(data)(
                (key, value if key == "length" and isinstance(value, torch.Tensor) else self._prepare_input(value))
                for key, value in data.items()
            )
        if isinstance(data, tuple):
            return tuple(self._prepare_input(value) for value in data)
        if isinstance(data, list):
            return [self._prepare_input(value) for value in data]
        return data

    def _move_model_to_device(self, model: torch.nn.Module, device: torch.device) -> None:
        if self.runtime is not None:
            device = self.runtime.device
        super()._move_model_to_device(model, device)

    def evaluation_loop(self, *args, **kwargs):
        """Add per-disease C-index on the validation cohort to the eval metrics."""
        output = super().evaluation_loop(*args, **kwargs)
        if self._cindex_cohort is None:
            return output
        try:
            # Local import to avoid the import cycle: eval_cindex imports from train.
            from genterp.eval_cindex import cindex_by_disease, score_risks

            # self.model can be a stale copy; score the weights being trained.
            live_model = self.accelerator.unwrap_model(self.model_wrapped)
            risks = score_risks(live_model, self._cindex_cohort, self.runtime)
            c_values: list[float] = []
            for name, result in cindex_by_disease(self._cindex_cohort, risks[:, None]).items():
                if result["c_index"] is None:
                    continue
                key = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
                output.metrics[f"eval_cindex_{key}"] = result["c_index"]
                c_values.append(result["c_index"])
            if c_values:
                output.metrics["eval_cindex_mean"] = float(np.mean(c_values))
                output.metrics["eval_cindex_n_diseases"] = len(c_values)
        except Exception as exc:  # noqa: BLE001 — never break training on eval failure
            print(f"[cindex] in-loop eval skipped: {type(exc).__name__}: {exc}")
        return output

    def _load_optimizer_and_scheduler(self, checkpoint: str | None) -> None:
        if checkpoint is not None and self.reset_training_state_on_resume:
            return
        super()._load_optimizer_and_scheduler(checkpoint)

    def _load_scaler(self, checkpoint: str | None) -> None:
        if checkpoint is not None and self.reset_training_state_on_resume:
            return
        super()._load_scaler(checkpoint)

    def _load_rng_state(self, checkpoint: str | None) -> None:
        if checkpoint is None or self.reset_training_state_on_resume:
            return
        super()._load_rng_state(checkpoint)


def latest_checkpoint(output_dir: str | Path) -> str | None:
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None
    checkpoints = []
    for path in output_dir.iterdir():
        match = CHECKPOINT_RE.match(path.name)
        if path.is_dir() and match and checkpoint_is_complete(path):
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        return None
    return str(max(checkpoints)[1])


def final_model_path(output_dir: str | Path) -> str | None:
    pointer = Path(output_dir) / FINAL_POINTER_FILE
    if not pointer.is_file():
        return None
    final_dir = pointer.parent / json.loads(pointer.read_text())["path"]
    return str(final_dir) if model_dir_is_complete(final_dir) else None


def runtime_state(runtime: TorchRuntime) -> dict[str, object]:
    return {
        "device_type": runtime.device.type,
        "cuda_capability": list(runtime.cuda_capability) if runtime.cuda_capability is not None else None,
        "precision": "bf16" if runtime.bf16 else "fp16" if runtime.fp16 else "fp32",
        "tf32": runtime.tf32,
        "torch_compile": runtime.torch_compile,
        "torch_compile_backend": runtime.torch_compile_backend,
        "torch_compile_mode": runtime.torch_compile_mode,
        "optim": runtime.optim,
        "use_data_parallel": runtime.use_data_parallel,
    }


def write_runtime_state(path: str | Path, runtime: TorchRuntime) -> None:
    atomic_write_json(Path(path) / RUNTIME_STATE_FILE, runtime_state(runtime))


def checkpoint_runtime_state(path: str | Path) -> dict[str, object] | None:
    state_path = Path(path) / RUNTIME_STATE_FILE
    if not state_path.is_file():
        return None
    try:
        return dict(json.loads(state_path.read_text()))
    except json.JSONDecodeError:
        return None


def why_reset_training_state(
    checkpoint: str | Path, runtime: TorchRuntime, cfg: GenterpConfig, atom_registry: dict[str, int]
) -> list[str]:
    """What changed since the checkpoint. Adam's moments fit only the parameters they were made for."""
    saved_cfg = json.loads((Path(checkpoint) / "config.json").read_text())["genterp_cfg"]
    changed = {
        "hardware": checkpoint_runtime_state(checkpoint) != runtime_state(runtime),
        "atom registry": load_atom_registry(Path(checkpoint) / ATOM_REGISTRY_FILE) != atom_registry,
        "number of ancestors": saved_cfg["n_ancestor_rows"] != cfg.n_ancestor_rows,
    }
    return [name for name, differs in changed.items() if differs]


def atomic_write_json(path: str | Path, data: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_atom_registry(path: str | Path) -> dict[str, int] | None:
    path = Path(path)
    if not path.is_file():
        return None
    registry = json.loads(path.read_text())
    validate_atom_registry(registry)
    return registry


def write_atom_registry_snapshot(path: str | Path, registry: dict[str, int] | None) -> None:
    if registry is None:
        return
    validate_atom_registry(registry)
    atomic_write_json(Path(path) / ATOM_REGISTRY_FILE, registry)


def load_model_state_from_dir(model: GenterpForCausalLM, path: str | Path) -> None:
    model.load_state_dict(load_file(Path(path) / "model.safetensors", device="cpu"), strict=False)


def model_dir_is_complete(path: str | Path) -> bool:
    return all((Path(path) / name).is_file() for name in ("config.json", "model.safetensors"))


def checkpoint_is_complete(path: str | Path) -> bool:
    path = Path(path)
    return (
        model_dir_is_complete(path)
        and (path / "trainer_state.json").is_file()
        and (path / "optimizer.pt").is_file()
        and (path / "scheduler.pt").is_file()
        and checkpoint_runtime_state(path) is not None
    )


def save_final_model(
    trainer: transformers.Trainer,
    output_dir: str | Path,
    runtime: TorchRuntime,
    atom_registry: dict[str, int] | None = None,
) -> None:
    output_dir = Path(output_dir)
    final_dir = output_dir / f"final-{trainer.state.global_step}-{uuid.uuid4().hex[:12]}"
    tmp_dir = output_dir / f".{final_dir.name}.tmp"
    trainer.save_model(str(tmp_dir))
    if not trainer.is_world_process_zero():
        return  # Only the first process has written the weights.
    write_runtime_state(tmp_dir, runtime)
    write_atom_registry_snapshot(tmp_dir, atom_registry)
    tmp_dir.replace(final_dir)
    atomic_write_json(output_dir / FINAL_POINTER_FILE, {"path": final_dir.name})


def _load_ancestors(path: Path) -> tuple[torch.Tensor, int] | None:
    """Read the table that ``scripts/build_ancestors.py`` describes, and its number of ancestors.

    Without the file the embedding stays flat. Ancestor vectors start at zero, so
    adding the table does not change the first output of a warm-started model.
    """
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    return torch.from_numpy(data["ancestor_ids"]), int(data["n_ancestor_rows"])


def _load_value_stats(path: Path, vocab: AtomVocab, n_atoms: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(n_atoms if n_atoms is not None else len(vocab))
    mu = torch.zeros(n)
    sigma = torch.ones(n)
    has_mag = torch.zeros(n, dtype=torch.bool)
    for code, s in json.loads(path.read_text()).items():
        a = vocab.encode(code)
        if a != 0:
            mu[a] = float(s["mu"])
            sigma[a] = max(float(s["sigma"]), 1e-6)
            has_mag[a] = True
    return mu, sigma, has_mag


def gradient_checkpointing_enabled(runtime: TorchRuntime) -> bool:
    return runtime.device.type == "cuda" and runtime.auto_find_batch_size


def build_training_args(output_dir: str | Path, runtime: TorchRuntime) -> dict[str, object]:
    use_gradient_checkpointing = gradient_checkpointing_enabled(runtime)
    training_args: dict[str, object] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": runtime.per_device_train_batch_size,
        "per_device_eval_batch_size": runtime.per_device_train_batch_size,
        "learning_rate": 3e-4,
        # Sampled mark losses and rare values give noisy gradients. A beta2 of 0.95
        # forgets an outlier batch in about 14 steps, the default 0.999 in about 700.
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "weight_decay": 0.05,
        "max_grad_norm": 1.0,
        "warmup_steps": WARMUP_STEPS,
        "max_steps": MAX_STEPS,
        "lr_scheduler_type": "warmup_stable_decay",
        "lr_scheduler_kwargs": {
            "num_decay_steps": WSD_DECAY_STEPS,
            "decay_type": "linear",
            "min_lr_ratio": 0.0,
        },
        "bf16": runtime.bf16,
        "fp16": runtime.fp16,
        "tf32": runtime.tf32,
        "torch_compile": runtime.torch_compile,
        "save_strategy": "steps",
        "save_steps": SAVE_STEPS,
        "save_total_limit": SAVE_TOTAL_LIMIT,
        "eval_strategy": "steps",
        "eval_steps": EVAL_STEPS,
        "prediction_loss_only": True,
        "logging_steps": LOGGING_STEPS,
        "logging_first_step": True,
        "optim": runtime.optim,
        "dataloader_num_workers": runtime.dataloader_num_workers,
        "dataloader_persistent_workers": True,
        "dataloader_pin_memory": runtime.dataloader_pin_memory,
        "dataloader_prefetch_factor": runtime.dataloader_prefetch_factor,
        "dataloader_drop_last": True,
        "train_sampling_strategy": "group_by_length",
        "length_column_name": "length",
        "remove_unused_columns": False,
        "report_to": "none",
        "skip_memory_metrics": True,
        "restore_callback_states_from_checkpoint": True,
        "auto_find_batch_size": runtime.auto_find_batch_size,
        "gradient_checkpointing": use_gradient_checkpointing,
        # The value head and the ancestor table get no gradient in batches with
        # no measured values or in flat-embedding mode. DDP errors on that
        # unless told to look for unused parameters.
        "ddp_find_unused_parameters": True,
    }
    if use_gradient_checkpointing:
        training_args["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if runtime.torch_compile:
        training_args["torch_compile_backend"] = runtime.torch_compile_backend
        training_args["torch_compile_mode"] = runtime.torch_compile_mode
    return training_args


def tensor_core_padding_multiple(runtime: TorchRuntime) -> int | None:
    if runtime.device.type == "cuda" and (runtime.fp16 or runtime.bf16):
        return 8
    return None


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train Genterp on AoU OMOP.")
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Build a ~1000× smaller model (dim=32, heads=2, layers=2) for quick iteration. "
        "Pair with `scripts.aou_etl --tiny` to also use the 10× downsampled cohort.",
    )
    args = parser.parse_args(argv)
    tiny = args.tiny

    install_crash_diagnostics()
    setup = ProgressLogger("train_setup")
    runtime = configure_torch_runtime()
    setup.log(
        "torch runtime",
        f"accelerator={accelerator_label(runtime)} batch_per_device={runtime.per_device_train_batch_size}",
    )

    etl = Path.home() / "genterp" / "etl"
    # Separate, so that a tiny run is no warm start for the full model.
    output_dir = Path.home() / "genterp" / ("runs-tiny" if tiny else "runs")

    vocab = AtomVocab(dict(json.loads((etl / "vocab.json").read_text())))
    current_atom_registry = load_atom_registry(etl / ATOM_REGISTRY_FILE)
    if current_atom_registry is None:
        raise SystemExit(f"no {ATOM_REGISTRY_FILE} under {etl}; run scripts/aou_etl.py first")
    n_atoms = max(current_atom_registry.values(), default=0) + 1
    setup.log("vocabulary", f"mapped_codes={len(vocab.code_to_atom):,} registry_atoms={len(current_atom_registry):,} max_id={n_atoms - 1:,}")

    # Train and eval share one decompressed copy, about 20GB.
    event_store = EventStore.from_parquet(etl / "events.parquet")
    train_dataset = CohortDataset(
        etl,
        split="train",
        events=event_store,
        window_policy="mixed",
        mixed_tail_weight=0.35,
        max_windows_per_subject=8,
        same_time_shuffle=True,
        event_drop_prob=0.02,
    )
    eval_dataset: Dataset = CohortDataset(etl, split="validation", events=event_store, window_policy="last")
    if len(eval_dataset) > EVAL_SUBSAMPLE_SIZE:
        # Random, because the longest records come from the heaviest users of care.
        order = np.random.default_rng(EVAL_SUBSAMPLE_SEED).permutation(len(eval_dataset))[:EVAL_SUBSAMPLE_SIZE]
        eval_dataset = _LengthAwareSubset(eval_dataset, order.tolist())
    setup.log(
        "datasets",
        f"train_samples={len(train_dataset):,} eval_subjects={len(eval_dataset):,} "
        f"RSS={psutil.Process().memory_info().rss / 1e9:.2f}GB",
    )

    pending_ancestors = _load_ancestors(etl / ANCESTORS_FILE)
    target_n_ancestor_rows = pending_ancestors[1] if pending_ancestors is not None else 0
    target_n_ancestor_cols = int(pending_ancestors[0].shape[1]) if pending_ancestors is not None else 0
    # --tiny has about 1/1000 of the parameters: they scale as layers * dim^2.
    size = {"dim": 32, "n_heads": 2, "n_layers": 2} if tiny else {"dim": 512, "n_heads": 8, "n_layers": 8}
    cfg = GenterpConfig(
        n_atoms=n_atoms,
        **size,
        n_ancestor_rows=target_n_ancestor_rows,
        n_ancestor_cols=target_n_ancestor_cols,
        bag_loss_weight=BAG_LOSS_WEIGHT,
        bag_loss_negatives=BAG_LOSS_NEGATIVES,
    )
    setup.log(
        "model config",
        f"n_atoms={cfg.n_atoms:,} dim={cfg.dim} layers={cfg.n_layers} "
        f"n_ancestor_rows={cfg.n_ancestor_rows} n_ancestor_cols={cfg.n_ancestor_cols}",
    )

    resume_checkpoint = latest_checkpoint(output_dir)
    start_from = resume_checkpoint or final_model_path(output_dir)
    reset_reasons = why_reset_training_state(resume_checkpoint, runtime, cfg, current_atom_registry) if resume_checkpoint else []
    model = GenterpForCausalLM(GenterpHFConfig(genterp_cfg=asdict(cfg)))
    if start_from is not None:
        model.configure_atom_registry_remap(load_atom_registry(Path(start_from) / ATOM_REGISTRY_FILE), current_atom_registry)
        if resume_checkpoint is None:
            load_model_state_from_dir(model, start_from)
    setup.log(
        "model",
        f"params={count_parameters(model):,} start_from={start_from} resume={resume_checkpoint is not None} "
        f"optimizer state reset for a new: {', '.join(reset_reasons) or None}",
    )

    train_atom_counts = train_dataset.atom_counts(model.model.cfg.n_atoms)
    model.model.tpp.set_mark_noise_distribution(torch.from_numpy(train_atom_counts))
    mu, sigma, has_mag = _load_value_stats(etl / "value_stats.json", vocab, model.model.cfg.n_atoms)
    model.model.value_mod.set_stats(mu, sigma, has_mag)
    setup.log("training events", f"tokens={int(train_atom_counts.sum()):,} magnitude_atoms={int(has_mag.sum().item()):,}")

    if pending_ancestors is not None:
        ancestor_ids, _ = pending_ancestors
        if ancestor_ids.shape[0] == cfg.n_atoms:
            model.model.embed.set_ancestor_ids(ancestor_ids)
        else:
            print(
                f"[ancestors] shape mismatch: file has {ancestor_ids.shape[0]} atoms, "
                f"model has {cfg.n_atoms}; skipping. Rebuild {ANCESTORS_FILE} from current vocab."
            )

    cindex_cohort = None
    try:
        from genterp.eval_cindex import prepare_cindex_cohort

        cindex_cohort = prepare_cindex_cohort(
            etl, vocab,
            events=event_store,
            pin_memory=runtime.dataloader_pin_memory,
            max_subjects=CINDEX_MAX_SUBJECTS_IN_LOOP,
            split="validation",
        )
        setup.log("C-index cohort", f"subjects={len(cindex_cohort.subjects):,} diseases={len(cindex_cohort.diseases)}")
    except Exception as exc:  # noqa: BLE001 — survival eval is optional; never block training
        print(f"[cindex] cohort prep skipped: {type(exc).__name__}: {exc}")

    data_collator = partial(collate, pad_to_multiple_of=tensor_core_padding_multiple(runtime))
    trainer = GenterpTrainer(
        model=model,
        args=transformers.TrainingArguments(**build_training_args(output_dir, runtime)),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        runtime=runtime,
        reset_training_state_on_resume=bool(reset_reasons),
        cindex_cohort=cindex_cohort,
        callbacks=[RuntimeStateCallback(runtime, current_atom_registry), VerboseTrainerProgressCallback()],
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    save_final_model(trainer, output_dir, runtime, current_atom_registry)
    setup.log("final model saved", f"output_dir={output_dir} global_step={trainer.state.global_step:,}")


if __name__ == "__main__":
    main()
