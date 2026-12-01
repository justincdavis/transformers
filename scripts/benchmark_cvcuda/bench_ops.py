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
"""
Operation-level benchmark of the CV-CUDA image processing backend against the torchvision backend on the same GPU.

Resizing and normalization are the two operations `CvcudaBackend` runs on CV-CUDA, measured through the backend
methods. Cropping and padding stay on torchvision in the backend: they are measured with `cvcuda.tv` to check that
choice.

    python scripts/benchmark_cvcuda/bench_ops.py --output scripts/benchmark_cvcuda/results_ops.json
"""

import argparse
import json

import cvcuda.tv
import numpy as np
import torch
from common import environment, format_ms, markdown_table, speedup, synthetic_image, try_measure
from PIL import Image
from torchvision.transforms.v2 import functional as tvF

from transformers.image_processing_backends import CvcudaBackend, TorchvisionBackend
from transformers.image_utils import PILImageResampling, SizeDict


SOURCE_SIZES = {"480p": (480, 640), "1080p": (1080, 1920), "4K": (2160, 3840)}
# 4K batches of 32 do not fit the float copies torchvision makes on an 8 GB GPU
BATCH_SIZES = {"480p": (1, 8, 32), "1080p": (1, 8, 32), "4K": (1, 8)}
TARGET_SIZES = (224, 448)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
SIGLIP_MEAN, SIGLIP_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def batch_of(name: str, batch_size: int) -> torch.Tensor:
    height, width = SOURCE_SIZES[name]
    image = torch.from_numpy(synthetic_image(height, width)).permute(2, 0, 1)
    return image.unsqueeze(0).repeat(batch_size, 1, 1, 1).contiguous().cuda()


def bench_resize(torchvision_backend, cvcuda_backend):
    rows = []
    for resample in (PILImageResampling.BILINEAR, PILImageResampling.BICUBIC):
        for name in SOURCE_SIZES:
            for batch_size in BATCH_SIZES[name]:
                images = batch_of(name, batch_size)
                for target in TARGET_SIZES:
                    size = SizeDict(height=target, width=target)
                    rows.append(
                        {
                            "operation": f"resize {resample.name.lower()}",
                            "input": f"{batch_size} x {name}",
                            "output": f"{target}x{target}",
                            "torchvision": try_measure(
                                lambda: torchvision_backend.resize(images, size, resample=resample), on_gpu=True
                            ),
                            "cvcuda": try_measure(
                                lambda: cvcuda_backend.resize(images, size, resample=resample), on_gpu=True
                            ),
                        }
                    )
                torch.cuda.empty_cache()

    # Upscaling, as done for the tiles of high-resolution image processors
    for batch_size in (1, 8, 32):
        images = batch_of("480p", batch_size)[:, :, :224, :224].contiguous()
        size = SizeDict(height=448, width=448)
        rows.append(
            {
                "operation": "resize bicubic",
                "input": f"{batch_size} x 224x224",
                "output": "448x448",
                "torchvision": try_measure(
                    lambda: torchvision_backend.resize(images, size, resample=PILImageResampling.BICUBIC), on_gpu=True
                ),
                "cvcuda": try_measure(
                    lambda: cvcuda_backend.resize(images, size, resample=PILImageResampling.BICUBIC), on_gpu=True
                ),
            }
        )
    return rows


def bench_lanczos(torchvision_backend, cvcuda_backend):
    """Lanczos: CV-CUDA on the GPU against the two implementations of the actual filter, both on the CPU."""
    rows = []
    for name in ("480p", "1080p", "4K"):
        for batch_size in (1, 8):
            images = batch_of(name, batch_size)
            images_cpu = images.cpu()
            pil_images = [Image.fromarray(image.permute(1, 2, 0).numpy()) for image in images_cpu]
            size = SizeDict(height=384, width=384)

            def resize_pil():
                return [np.asarray(image.resize((384, 384), Image.Resampling.LANCZOS)) for image in pil_images]

            rows.append(
                {
                    "operation": "resize lanczos",
                    "input": f"{batch_size} x {name}",
                    "output": "384x384",
                    "pil_cpu": try_measure(resize_pil, on_gpu=False, min_iterations=5),
                    "torchvision_cpu": try_measure(
                        lambda: torchvision_backend.resize(images_cpu, size, resample=PILImageResampling.LANCZOS),
                        on_gpu=False,
                        min_iterations=5,
                    ),
                    "cvcuda": try_measure(
                        lambda: cvcuda_backend.resize(images, size, resample=PILImageResampling.LANCZOS), on_gpu=True
                    ),
                }
            )
            torch.cuda.empty_cache()
    return rows


def bench_normalize(torchvision_backend, cvcuda_backend):
    rows = []
    for label, mean, std in (
        ("per-channel (CLIP)", CLIP_MEAN, CLIP_STD),
        ("uniform (SigLIP)", SIGLIP_MEAN, SIGLIP_STD),
    ):
        for batch_size in (1, 8, 32):
            for side in (224, 448):
                images = batch_of("480p", batch_size)[:, :, :side, :side].contiguous()
                args = (True, 1 / 255, True, mean, std)
                rows.append(
                    {
                        "operation": f"rescale+normalize, {label}",
                        "input": f"{batch_size} x {side}x{side}",
                        "output": "float32",
                        "torchvision": try_measure(
                            lambda: torchvision_backend.rescale_and_normalize(images, *args), on_gpu=True
                        ),
                        "cvcuda": try_measure(
                            lambda: cvcuda_backend.rescale_and_normalize(images, *args), on_gpu=True
                        ),
                    }
                )
    return rows


def bench_crop_and_pad():
    """Operations the backend leaves on torchvision, measured with CV-CUDA's torchvision-style functions."""
    rows = []
    for batch_size in (1, 8, 32):
        images = batch_of("480p", batch_size)[:, :, :448, :448].contiguous()
        rows.append(
            {
                "operation": "center crop",
                "input": f"{batch_size} x 448x448",
                "output": "336x336",
                "torchvision": try_measure(lambda: tvF.crop(images, 56, 56, 336, 336), on_gpu=True),
                "cvcuda": try_measure(lambda: cvcuda.tv.crop(images, 56, 56, 336, 336), on_gpu=True),
            }
        )
        rows.append(
            {
                "operation": "pad (constant)",
                "input": f"{batch_size} x 448x448",
                "output": "448x672",
                "torchvision": try_measure(lambda: tvF.pad(images, [0, 0, 224, 0], fill=0), on_gpu=True),
                "cvcuda": try_measure(lambda: cvcuda.tv.pad(images, [0, 0, 224, 0], fill=0), on_gpu=True),
            }
        )
    return rows


def render(results: dict) -> str:
    sections = []
    gpu_rows = [
        [
            row["operation"],
            row["input"],
            row["output"],
            format_ms(row["torchvision"]),
            format_ms(row["cvcuda"]),
            speedup(row["torchvision"], row["cvcuda"]),
            f"{row['torchvision'].get('peak_extra_mb', float('nan')):.0f}",
            f"{row['cvcuda'].get('peak_extra_mb', float('nan')):.0f}",
        ]
        for key in ("resize", "normalize", "crop_and_pad")
        for row in results[key]
    ]
    header = [
        "operation",
        "input (uint8)",
        "output",
        "torchvision-cuda (ms)",
        "cvcuda (ms)",
        "speedup",
        "torchvision peak MB",
        "cvcuda peak MB",
    ]
    sections.append("### GPU operations: torchvision on CUDA vs CV-CUDA\n\n" + markdown_table(header, gpu_rows))

    lanczos_rows = [
        [
            row["input"],
            row["output"],
            format_ms(row["pil_cpu"]),
            format_ms(row["torchvision_cpu"]),
            format_ms(row["cvcuda"]),
            speedup(row["pil_cpu"], row["cvcuda"]),
            speedup(row["torchvision_cpu"], row["cvcuda"]),
        ]
        for row in results["lanczos"]
    ]
    header = [
        "input (uint8)",
        "output",
        "PIL, CPU (ms)",
        "torchvision, CPU (ms)",
        "cvcuda (ms)",
        "speedup vs PIL",
        "speedup vs torchvision CPU",
    ]
    sections.append(
        "### Lanczos resize: the actual filter on a CPU vs CV-CUDA on the GPU\n\n"
        "The torchvision backend has no Lanczos filter on a GPU (it uses bicubic there), so the baselines are the "
        "CPU implementations.\n\n" + markdown_table(header, lanczos_rows)
    )
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="results_ops.json", help="Where to write the results as JSON.")
    args = parser.parse_args()

    torchvision_backend, cvcuda_backend = TorchvisionBackend(), CvcudaBackend()
    results = {
        "environment": environment(),
        "resize": bench_resize(torchvision_backend, cvcuda_backend),
        "lanczos": bench_lanczos(torchvision_backend, cvcuda_backend),
        "normalize": bench_normalize(torchvision_backend, cvcuda_backend),
        "crop_and_pad": bench_crop_and_pad(),
    }
    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)
    markdown = render(results)
    with open(args.output.replace(".json", ".md"), "w", encoding="utf-8") as output_file:
        output_file.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
