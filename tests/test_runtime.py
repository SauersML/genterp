from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from genterp.runtime import TorchRuntime, configure_torch_runtime
from genterp.train import build_training_args

GIB = 1024**3


def _choose(monkeypatch: pytest.MonkeyPatch, *gpus: tuple[int, int, int, int]) -> TorchRuntime:
    """The runtime on a machine with these GPUs: capability (two numbers), GiB of memory, processors."""
    current = []
    properties = [
        SimpleNamespace(major=major, minor=minor, total_memory=gib * GIB, multi_processor_count=processors)
        for major, minor, gib, processors in gpus
    ]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(gpus))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties.__getitem__)
    monkeypatch.setattr(torch.cuda, "set_device", current.append)
    runtime = configure_torch_runtime()
    assert current == [runtime.device.index]
    return runtime


@pytest.mark.parametrize("gib, batch_size", [(12, 1), (15, 2), (23, 2), (40, 4), (64, 8), (80, 16), (180, 32)])
def test_batch_size_grows_with_memory(gib: int, batch_size: int):
    assert TorchRuntime(torch.device("cuda", 0), (8, 0), memory=gib).batch_size == batch_size


@pytest.mark.parametrize("capability, precision, compile_mode, optim", [
    ((6, 1), "fp32", None, "adamw_torch"),
    ((7, 5), "fp16", None, "adamw_torch_fused"),
    ((8, 0), "bf16", "reduce-overhead", "adamw_torch_fused"),
    ((9, 0), "bf16", "max-autotune", "adamw_torch_fused"),
])
def test_a_gpu_gets_only_what_it_supports(monkeypatch, tmp_path, capability, precision, compile_mode, optim):
    runtime = _choose(monkeypatch, (*capability, 24, 80))
    args = build_training_args(tmp_path, runtime)

    assert runtime.precision == precision
    assert (args["bf16"], args["fp16"]) == (precision == "bf16", precision == "fp16")
    assert args["tf32"] == args["torch_compile"] == (compile_mode is not None)
    assert args["torch_compile_mode"] == compile_mode
    assert args["optim"] == optim


@pytest.mark.parametrize("gpus, best", [
    ([(7, 5, 16, 40), (9, 0, 180, 120), (8, 0, 80, 108), (8, 9, 24, 60)], 1),
    ([(6, 1, 80, 20), (7, 5, 16, 40), (7, 0, 16, 80)], 2),
    ([(8, 0, 40, 100)] * 4, 0),
])
def test_one_process_takes_the_best_gpu(monkeypatch, gpus, best):
    assert _choose(monkeypatch, *gpus).device == torch.device("cuda", best)


def test_each_process_of_accelerate_takes_its_own_gpu(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")

    assert _choose(monkeypatch, *[(8, 0, 64, 80)] * 4).device == torch.device("cuda", 2)


@pytest.mark.parametrize("mps, device", [(True, "mps"), (False, "cpu")])
def test_without_cuda(monkeypatch, tmp_path, mps, device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    runtime = configure_torch_runtime()
    args = build_training_args(tmp_path, runtime)

    assert runtime.device.type == device
    assert not any(args[name] for name in ("bf16", "fp16", "tf32", "torch_compile", "dataloader_pin_memory"))
    assert args["optim"] == "adamw_torch"
