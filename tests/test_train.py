from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers.trainer_pt_utils import LengthGroupedSampler

from genterp.data import collate
from genterp.runtime import TorchRuntime
from genterp.train import (
    EVAL_STEPS,
    LOGGING_STEPS,
    SAVE_STEPS,
    SAVE_TOTAL_LIMIT,
    GenterpForCausalLM,
    GenterpHFConfig,
    GenterpTrainer,
    build_training_args,
    checkpoint_is_complete,
    checkpoint_runtime_state,
    final_model_path,
    latest_checkpoint,
    save_final_model,
    why_reset_training_state,
    write_atom_registry_snapshot,
    write_runtime_state,
)


class _LengthDataset:
    lengths = [8, 2, 4]

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int) -> dict:
        return {"event_atoms": [1] * self.lengths[idx]}


class _SaveModelTrainer:
    state = type("State", (), {"global_step": 7})()

    def __init__(self, rank: int = 0) -> None:
        self.rank = rank

    def is_world_process_zero(self) -> bool:
        return self.rank == 0

    def save_model(self, path: str) -> None:
        if self.rank == 0:
            _write_model_dir(Path(path))


AMPERE = TorchRuntime(torch.device("cuda", 0), capability=(8, 0), memory=40, dataloader_num_workers=2)
VOLTA = TorchRuntime(torch.device("cuda", 0), capability=(7, 0), memory=40, dataloader_num_workers=2)


def _write_model_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")


def _write_complete_checkpoint(path: Path) -> None:
    _write_model_dir(path)
    (path / "trainer_state.json").write_text("{}")
    (path / "optimizer.pt").write_bytes(b"optimizer")
    (path / "scheduler.pt").write_bytes(b"scheduler")
    write_runtime_state(path, AMPERE)


def test_latest_checkpoint_empty_dir(tmp_path: Path):
    assert latest_checkpoint(tmp_path) is None


def test_latest_checkpoint_selects_highest_complete_step(tmp_path: Path):
    _write_complete_checkpoint(tmp_path / "checkpoint-2")
    _write_complete_checkpoint(tmp_path / "checkpoint-10")

    assert latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-10")


def test_latest_checkpoint_ignores_partial_higher_step(tmp_path: Path):
    _write_complete_checkpoint(tmp_path / "checkpoint-2")
    partial = tmp_path / "checkpoint-10"
    _write_model_dir(partial)
    (partial / "trainer_state.json").write_text("{}")

    assert not checkpoint_is_complete(partial)
    assert latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-2")


def test_final_model_path_requires_config_and_weights(tmp_path: Path):
    assert final_model_path(tmp_path) is None

    final = tmp_path / "final-1"
    final.mkdir()
    (tmp_path / "final_checkpoint.json").write_text('{"path": "final-1"}')
    (final / "config.json").write_text("{}")
    assert final_model_path(tmp_path) is None

    (final / "model.safetensors").write_bytes(b"weights")
    assert final_model_path(tmp_path) == str(final)


def test_final_model_path_uses_atomic_pointer(tmp_path: Path):
    old_final = tmp_path / "final-1"
    new_final = tmp_path / "final-2"
    _write_model_dir(old_final)
    _write_model_dir(new_final)
    (tmp_path / "final_checkpoint.json").write_text('{"path": "final-2"}')

    assert final_model_path(tmp_path) == str(new_final)


def test_save_final_model_writes_versioned_final_and_pointer(tmp_path: Path):
    save_final_model(_SaveModelTrainer(), tmp_path, AMPERE)

    final_path = final_model_path(tmp_path)

    assert final_path is not None
    assert Path(final_path).name.startswith("final-7-")
    assert checkpoint_runtime_state(final_path) is not None


def test_only_the_first_process_names_the_final_model(tmp_path: Path):
    save_final_model(_SaveModelTrainer(rank=1), tmp_path, AMPERE)

    assert list(tmp_path.iterdir()) == []


def test_training_state_is_reset_when_hardware_atoms_or_ancestors_change(tmp_path: Path):
    model = _model_with_ancestors([[0], [1], [2], [3]], [10, 20, 30])
    model.save_pretrained(tmp_path)
    write_runtime_state(tmp_path, AMPERE)
    write_atom_registry_snapshot(tmp_path, {"A": 7})
    concepts = model.model.embed.ancestor_concepts

    assert why_reset_training_state(tmp_path, AMPERE, concepts, {"A": 7}) == []
    assert why_reset_training_state(tmp_path, VOLTA, concepts, {"A": 7}) == ["hardware"]
    # As many ancestors as before, but one is another concept.
    changed = torch.tensor([10, 20, 31])
    assert why_reset_training_state(tmp_path, AMPERE, changed, {"A": 6, "B": 7}) == ["atom registry", "ancestors"]


def test_training_args_use_wsd_and_cuda_gradient_checkpointing(tmp_path: Path):
    args = build_training_args(tmp_path, AMPERE)

    from genterp.train import MAX_STEPS, WARMUP_STEPS, WSD_DECAY_STEPS
    assert args["lr_scheduler_type"] == "warmup_stable_decay"
    assert args["warmup_steps"] == WARMUP_STEPS
    assert args["max_steps"] == MAX_STEPS
    assert args["lr_scheduler_kwargs"] == {
        "num_decay_steps": WSD_DECAY_STEPS,
        "decay_type": "linear",
        "min_lr_ratio": 0.0,
    }
    assert args["logging_steps"] == LOGGING_STEPS
    assert args["eval_steps"] == EVAL_STEPS
    assert args["save_steps"] == SAVE_STEPS
    assert args["save_total_limit"] == SAVE_TOTAL_LIMIT
    assert args["gradient_checkpointing"] is True
    assert args["gradient_checkpointing_kwargs"] == {"use_reentrant": False}


def test_trainer_uses_dataset_lengths_for_grouped_sampling(tmp_path: Path):
    dataset = _LengthDataset()
    trainer = GenterpTrainer(
        model=torch.nn.Linear(1, 1),
        args=transformers.TrainingArguments(
            output_dir=str(tmp_path),
            per_device_train_batch_size=1,
            train_sampling_strategy="group_by_length",
        ),
        train_dataset=dataset,
    )

    sampler = trainer._get_train_sampler()

    assert isinstance(sampler, LengthGroupedSampler)
    assert sampler.lengths == dataset.lengths


def test_trainer_skips_incompatible_optimizer_and_scaler_state(tmp_path: Path, monkeypatch):
    def fail_load(*args, **kwargs):
        raise AssertionError("incompatible training state should not load")

    monkeypatch.setattr(transformers.Trainer, "_load_optimizer_and_scheduler", fail_load)
    monkeypatch.setattr(transformers.Trainer, "_load_scaler", fail_load)

    trainer = GenterpTrainer(
        model=torch.nn.Linear(1, 1),
        args=transformers.TrainingArguments(output_dir=str(tmp_path)),
        reset_training_state_on_resume=True,
    )

    trainer._load_optimizer_and_scheduler(str(tmp_path))
    trainer._load_scaler(str(tmp_path))


def _tiny_genterp_model(
    n_atoms: int,
    *,
    n_ancestor_rows: int = 0,
) -> GenterpForCausalLM:
    cfg_dict = {
        "n_atoms": n_atoms,
        "dim": 16,
        "n_heads": 2,
        "n_layers": 2,
        "n_static_blocks": 1,
        "k_static_summary": 2,
        "n_time_mix": 2,
        "time_phi_dim": 4,
        "n_ancestor_rows": n_ancestor_rows,
    }
    return GenterpForCausalLM(GenterpHFConfig(genterp_cfg=cfg_dict))


def test_load_state_dict_remaps_vocab_rows_by_atom_registry(capsys):
    """Shared atoms load by canonical code even when numeric ids changed."""
    n_old, n_new = 4, 5
    old = _tiny_genterp_model(n_atoms=n_old)
    new = _tiny_genterp_model(n_atoms=n_new)
    old_registry = {"diabetes": 1, "ckd": 2, "copd": 3}
    new_registry = {"ckd": 1, "diabetes": 2, "hf": 3, "copd": 4}
    new.configure_atom_registry_remap(old_registry, new_registry)

    norm_key = "model.norm.weight"
    emb_key = "model.embed.embedding.weight"
    assert norm_key in new.state_dict() and emb_key in new.state_dict()

    with torch.no_grad():
        old.state_dict()[norm_key].fill_(0.42)
        for i in range(n_old):
            old.state_dict()[emb_key][i].fill_(float(i) + 1.0)

    hf_row_before = new.state_dict()[emb_key][3].clone()
    result = new.load_state_dict(old.state_dict(), strict=True)

    # PAD copies from PAD, then canonical codes move to their current ids.
    assert torch.allclose(new.state_dict()[emb_key][0], torch.full_like(new.state_dict()[emb_key][0], 1.0))
    assert torch.allclose(new.state_dict()[emb_key][1], torch.full_like(new.state_dict()[emb_key][1], 3.0))
    assert torch.allclose(new.state_dict()[emb_key][2], torch.full_like(new.state_dict()[emb_key][2], 2.0))
    assert torch.allclose(new.state_dict()[emb_key][4], torch.full_like(new.state_dict()[emb_key][4], 4.0))
    assert torch.equal(new.state_dict()[emb_key][3], hf_row_before)
    assert torch.allclose(
        new.state_dict()[norm_key], torch.full_like(new.state_dict()[norm_key], 0.42)
    )
    assert emb_key not in set(result.missing_keys)
    captured = capsys.readouterr().out
    assert "[warm-start]" in captured
    assert "embedding.weight: found 4 of 5 rows" in captured


def test_load_state_dict_drops_vocab_shape_mismatch_without_registry(capsys):
    n_old, n_new = 10, 4
    old = _tiny_genterp_model(n_atoms=n_old)
    new = _tiny_genterp_model(n_atoms=n_new)

    emb_key = "model.embed.embedding.weight"
    with torch.no_grad():
        for i in range(n_old):
            old.state_dict()[emb_key][i].fill_(float(i) + 1.0)
    before = new.state_dict()[emb_key].clone()

    new.load_state_dict(old.state_dict(), strict=True)

    assert torch.equal(new.state_dict()[emb_key], before)
    captured = capsys.readouterr().out
    assert "embedding.weight: not loaded" in captured


def test_load_state_dict_preserves_strict_when_shapes_match(tmp_path: Path):
    """Normal resume (same vocab) is a no-op for the filter — strict semantics
    pass through unchanged, so missing/unexpected keys still raise as before."""
    a = _tiny_genterp_model(n_atoms=4)
    b = _tiny_genterp_model(n_atoms=4)

    # Same shapes everywhere — load_state_dict with strict=True must succeed.
    result = b.load_state_dict(a.state_dict(), strict=True)
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def _model_with_ancestors(table: list[list[int]], concepts: list[int]) -> GenterpForCausalLM:
    """Atom ``i`` has the ancestors in row ``i``. Every number in the vector of an ancestor is its concept id."""
    model = _tiny_genterp_model(n_atoms=len(table), n_ancestor_rows=len(concepts))
    model.model.embed.set_ancestors(torch.tensor(table), torch.tensor(concepts))
    with torch.no_grad():
        model.model.embed.ancestor_embedding.weight[1:] = torch.tensor(concepts)[:, None].float()
    return model


def test_ancestors_round_trip_through_save_pretrained(tmp_path: Path):
    model = _model_with_ancestors([[0, 0], [1, 0], [2, 3]], [10, 20, 30])

    model.save_pretrained(tmp_path)
    loaded = GenterpForCausalLM.from_pretrained(tmp_path)

    assert loaded.model.embed.has_ancestors()
    assert torch.equal(loaded.model.embed.weight, model.model.embed.weight)


def _save_as_an_older_version(model: GenterpForCausalLM, path: Path, **options) -> None:
    model.save_pretrained(path)
    config = json.loads((path / "config.json").read_text())
    config["genterp_cfg"] |= {"n_ancestor_cols": 2, "bag_loss_weight": 0.0, "bag_loss_negatives": 256, "per_subject_loss_norm": False, **options}
    (path / "config.json").write_text(json.dumps(config))
    weights = load_file(path / "model.safetensors")
    del weights["model.embed.ancestor_concepts"]
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})


def test_a_model_saved_by_an_older_version_loads(tmp_path: Path):
    model = _model_with_ancestors([[0, 0], [1, 0], [2, 3]], [10, 20, 30])
    _save_as_an_older_version(model, tmp_path)

    loaded = GenterpForCausalLM.from_pretrained(tmp_path)

    assert torch.equal(loaded.model.embed.weight, model.model.embed.weight)


@pytest.mark.parametrize("option", [{"per_subject_loss_norm": True}, {"bag_loss_weight": 0.5}])
def test_a_model_trained_with_a_retired_option_is_refused(tmp_path: Path, option: dict):
    _save_as_an_older_version(_model_with_ancestors([[0], [1]], [10]), tmp_path, **option)

    with pytest.raises(ValueError, match=next(iter(option))):
        GenterpForCausalLM.from_pretrained(tmp_path)


def test_ancestor_vectors_follow_their_concepts():
    """In a later vocabulary, concept 5 comes before the others, 20 is gone and 40 is new."""
    old = _model_with_ancestors([[0, 0], [1, 0], [2, 3]], [10, 20, 30])
    table = torch.tensor([[0, 0], [2, 0], [3, 1], [4, 0]])
    current = _tiny_genterp_model(n_atoms=4, n_ancestor_rows=4)
    current.model.embed.set_ancestors(table, torch.tensor([5, 10, 30, 40]))
    current.configure_atom_registry_remap({"A": 1, "B": 2}, {"A": 1, "B": 2, "C": 3})

    current.load_state_dict(old.state_dict())

    assert torch.equal(current.model.embed.ancestor_ids, table)
    assert current.model.embed.ancestor_embedding.weight[:, 0].tolist() == [0, 0, 10, 30, 0]


def test_a_loaded_model_is_the_saved_one(tmp_path: Path):
    model = _tiny_genterp_model(n_atoms=8, n_ancestor_rows=3)
    model.save_pretrained(tmp_path)
    loaded = GenterpForCausalLM.from_pretrained(tmp_path)

    # named_buffers also has those that are not saved, such as the rotary frequencies.
    for kind in ("named_parameters", "named_buffers"):
        expected, found = dict(getattr(model, kind)()), dict(getattr(loaded, kind)())
        assert expected.keys() == found.keys()
        assert [name for name in expected if not torch.equal(expected[name], found[name])] == []


class _Records:
    """A woman with three events and a man with two."""

    lengths = [3, 2]

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int) -> dict:
        n = self.lengths[idx]
        return {
            "sex": idx,
            "static_atoms": [1],
            "event_atoms": list(range(2, 2 + n)),
            "event_ages": np.arange(1, 1 + n, dtype=np.float32) * 9000,
            "event_values": np.full(n, np.nan, dtype=np.float32),
            "censor_age_days": 30000.0,
        }


def test_an_evaluation_logs_its_loss_the_parts_and_the_groups(tmp_path: Path):
    trainer = GenterpTrainer(
        model=_tiny_genterp_model(8),
        args=transformers.TrainingArguments(**build_training_args(tmp_path, TorchRuntime(torch.device("cpu")))),
        eval_dataset=_Records(),
        data_collator=collate,
    )
    trainer.evaluate()

    logged = trainer.state.log_history[-1]
    assert np.isfinite([logged["eval_loss"], logged["eval_time_nll"], logged["eval_mark_nll"]]).all()
    assert (logged["eval_group_sex_female_n"], logged["eval_group_sex_male_n"]) == (1, 1)
    groups = [logged[f"eval_group_sex_{sex}_time_nll"] for sex in ("female", "male")]
    assert logged["eval_worst_group_time_nll"] >= max(groups)


def test_logged_losses_cover_the_subjects_of_every_process(tmp_path: Path, monkeypatch):
    trainer = GenterpTrainer(model=torch.nn.Linear(1, 1), args=transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True))
    others = iter([{"time_nll": [3.0, 5.0], "value_nll_max": [2.0, 9.0]}, {"sex_male": [2.0, 3.0], "sex_female": [5.0]}])
    monkeypatch.setattr("genterp.train.gather_object", lambda own: [*own, next(others)])

    bucket = {"time_nll": [torch.tensor(1.0), torch.tensor(3.0)], "value_nll_max": [torch.tensor(3.0), torch.tensor(1.0)]}
    assert trainer._drain_loss_bucket(bucket, "eval_") == {"eval_time_nll": 3.0, "eval_value_nll_max": 9.0}
    trainer._group_losses = {"sex_male": [1.0]}
    assert trainer._drain_group_eval() == {
        "eval_group_sex_male_time_nll": 2.0,
        "eval_group_sex_male_n": 3,
        "eval_group_sex_female_time_nll": 5.0,
        "eval_group_sex_female_n": 1,
        "eval_worst_group_time_nll": 5.0,
    }
    assert not bucket and not trainer._group_losses


def test_one_process_keeps_its_batch_size_beside_other_gpus(tmp_path: Path):
    args = transformers.TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=3, use_cpu=True)
    args._n_gpu = 4  # What transformers finds on a machine with four.
    trainer = GenterpTrainer(model=torch.nn.Linear(1, 1), args=args)

    assert trainer._train_batch_size == trainer.args.train_batch_size == 3


def test_compute_loss_works_through_distributed_wrapper(tmp_path: Path):
    """run.sh launches DDP on multi-GPU boxes; the wrapper has no ``.loss``."""
    from tests._factories import make_batch

    model = _tiny_genterp_model(32)
    trainer = GenterpTrainer(model=model, args=transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True))
    batch = make_batch(n_atoms=32)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        wrapped = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
        for _ in range(2):  # the second pass fails if gradients were not reduced in the first
            trainer.compute_loss(wrapped, batch).backward()
    finally:
        torch.distributed.destroy_process_group()

    assert model.model.embed.embedding.weight.grad.abs().sum() > 0
    assert len(trainer._loss_accum_train["time_nll"]) == 2
