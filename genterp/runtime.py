"""Which device to run on, and how."""

from __future__ import annotations

import os
from bisect import bisect
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class TorchRuntime:
    device: torch.device
    capability: tuple[int, int] = (0, 0)  # Of a CUDA device: (8, 0) is Ampere, (9, 0) Hopper.
    memory: float = 0.0  # Of a CUDA device, in GiB.
    dataloader_num_workers: int = 0

    def __str__(self) -> str:
        if not self.is_cuda:
            return str(self.device)
        return f"{self.device} capability={self.capability[0]}.{self.capability[1]} memory={self.memory:.0f}GiB {self.precision}"

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def is_ampere(self) -> bool:
        """Or later: has bf16 and TF32, and gains from torch.compile."""
        return self.capability >= (8, 0)

    @property
    def compile_mode(self) -> str | None:
        return "max-autotune" if self.capability >= (9, 0) else "reduce-overhead" if self.is_ampere else None

    @property
    def precision(self) -> str:
        return "bf16" if self.is_ampere else "fp16" if self.capability >= (7, 0) else "fp32"

    @property
    def batch_size(self) -> int:
        """Subjects at a time, for training and for evaluation."""
        return 2 ** bisect((14, 24, 48, 80, 120), self.memory) if self.is_cuda else 2 if self.device.type == "mps" else 1

    @property
    def pad_to_multiple_of(self) -> int | None:
        """Tensor cores multiply blocks of 8."""
        return 8 if self.precision != "fp32" else None

    @property
    def prefetch_factor(self) -> int | None:
        return 4 if self.is_cuda else None

    def autocast(self) -> torch.autocast:
        """Mixed precision as in training, or full precision where the device has none."""
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[self.precision]
        return torch.autocast(device_type=self.device.type, dtype=dtype, enabled=dtype is not None)

    def grad_scaler(self) -> torch.amp.GradScaler:
        return torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")


def configure_torch_runtime() -> TorchRuntime:
    """Choose the device of this process and make it torch's current one."""
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        mps = torch.backends.mps.is_available()
        return TorchRuntime(torch.device("mps" if mps else "cpu"), dataloader_num_workers=4 if mps else 2)
    gpus = [torch.cuda.get_device_properties(index) for index in range(torch.cuda.device_count())]
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:  # Set by `accelerate launch`, one process for each GPU.
        index = int(os.environ["LOCAL_RANK"])
    else:
        index = max(
            range(len(gpus)), key=lambda i: (min(gpus[i].major, 8), gpus[i].total_memory, gpus[i].multi_processor_count)
        )
    torch.cuda.set_device(index)
    return TorchRuntime(
        torch.device("cuda", index),
        capability=(gpus[index].major, gpus[index].minor),
        memory=gpus[index].total_memory / 1024**3,
        dataloader_num_workers=min(8, max(2, (os.cpu_count() or 8) // 4)),
    )


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move a batch's tensors, except ``length``, which attention reads on the host."""
    non_blocking = device.type == "cuda"
    return {
        key: value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor) and key != "length" else value
        for key, value in batch.items()
    }
