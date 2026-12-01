# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Helpers shared by the CV-CUDA backend benchmarks: timing, synthetic images and a description of the machine."""

import importlib.metadata
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
from PIL import Image


def measure(function, on_gpu: bool, min_seconds: float = 1.0, min_iterations: int = 10, max_iterations: int = 300):
    """Time `function`, synchronizing the GPU around every call, and report milliseconds and peak GPU memory."""
    warmup_iterations = 3 if on_gpu else 1
    for _ in range(warmup_iterations):
        function()
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()

    times = []
    start = time.perf_counter()
    while len(times) < min_iterations or (time.perf_counter() - start < min_seconds and len(times) < max_iterations):
        iteration_start = time.perf_counter()
        function()
        if on_gpu:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - iteration_start) * 1e3)

    times.sort()
    result = {
        "median_ms": statistics.median(times),
        "p10_ms": times[int(0.1 * (len(times) - 1))],
        "p90_ms": times[int(0.9 * (len(times) - 1))],
        "iterations": len(times),
    }
    if on_gpu:
        # Memory PyTorch allocated on top of the inputs. CV-CUDA writes into tensors PyTorch allocates, so this
        # covers its outputs too, but not the scratch memory of its kernels.
        result["peak_extra_mb"] = (torch.cuda.max_memory_allocated() - allocated_before) / 2**20
    return result


def try_measure(function, on_gpu: bool, **kwargs):
    """`measure`, reporting an error (out of memory, unsupported input) instead of raising it."""
    try:
        return measure(function, on_gpu, **kwargs)
    except Exception as error:
        if on_gpu:
            torch.cuda.empty_cache()
        return {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"}


def synthetic_image(height: int, width: int, seed: int = 0) -> np.ndarray:
    """A deterministic `(height, width, 3)` uint8 image with photo-like smooth structure and some sensor noise."""
    generator = np.random.default_rng(seed)
    coarse = generator.integers(0, 256, (max(height // 32, 2), max(width // 32, 2), 3), dtype=np.uint8)
    image = np.asarray(Image.fromarray(coarse).resize((width, height), Image.Resampling.BICUBIC), dtype=np.int16)
    noise = generator.integers(-12, 13, (height, width, 3), dtype=np.int16)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def environment() -> dict:
    """Describe the hardware and the versions the numbers were measured with."""

    def run(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return "unknown"

    def version(*distribution_names):
        for distribution_name in distribution_names:
            try:
                return importlib.metadata.version(distribution_name)
            except importlib.metadata.PackageNotFoundError:
                continue
        return "not installed"

    cpu = "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            cpu = next(line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name"))
    except (OSError, StopIteration):
        pass

    return {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
        "driver": run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        "cpu": cpu,
        "cpu_threads_torch": torch.get_num_threads(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torchvision": version("torchvision"),
        "cvcuda": f"{version('cvcuda-cu13', 'cvcuda-cu12', 'cvcuda')}",
        "pillow": version("pillow"),
        "transformers_commit": run(["git", "rev-parse", "--short", "HEAD"]),
    }


def format_ms(result: dict | None) -> str:
    if result is None:
        return "–"
    if "error" in result:
        return "failed"
    return f"{result['median_ms']:.2f}"


def speedup(baseline: dict | None, candidate: dict | None) -> str:
    if not baseline or not candidate or "error" in baseline or "error" in candidate:
        return "–"
    return f"{baseline['median_ms'] / candidate['median_ms']:.2f}x"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)
