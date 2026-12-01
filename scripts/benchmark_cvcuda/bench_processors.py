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
Benchmark of whole image processors of vision-language models across backends, with the preprocessing configuration
of published checkpoints: PIL, torchvision on the CPU, torchvision on the GPU and CV-CUDA.

    python scripts/benchmark_cvcuda/bench_processors.py --output scripts/benchmark_cvcuda/results_processors.json
"""

import argparse
import collections
import contextlib
import json

import torch
from common import environment, format_ms, markdown_table, speedup, synthetic_image, try_measure
from PIL import Image
from torchvision.transforms.v2 import functional as tvF

from transformers import AutoImageProcessor, image_processing_backends


CHECKPOINTS = {
    "CLIP ViT-L/14-336 (LLaVA-1.5)": "openai/clip-vit-large-patch14-336",
    "SigLIP so400m-384": "google/siglip-so400m-patch14-384",
    "LLaVA-NeXT": "llava-hf/llava-v1.6-mistral-7b-hf",
    "LLaVA-OneVision": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    "Qwen2-VL": "Qwen/Qwen2-VL-2B-Instruct",
    "SmolVLM": "HuggingFaceTB/SmolVLM-Instruct",
    "InternVL3": "OpenGVLab/InternVL3-1B-hf",
    "Pixtral": "mistral-community/pixtral-12b",
}

# (height, width) of the images of a batch, cycled through. Photos, screenshots and phone pictures.
IMAGE_SIZES = {
    "1080p": [(1080, 1920)],
    "mixed": [
        (480, 640),
        (768, 1024),
        (1080, 1920),
        (4032, 3024),
        (1200, 800),
        (2160, 3840),
        (600, 600),
        (1536, 2048),
    ],
}
BATCH_SIZES = (1, 8)
BACKENDS = ("pil", "torchvision-cpu", "torchvision-cuda", "cvcuda")


def make_images(sizes: str, batch_size: int):
    shapes = [IMAGE_SIZES[sizes][index % len(IMAGE_SIZES[sizes])] for index in range(batch_size)]
    arrays = [synthetic_image(height, width, seed=index) for index, (height, width) in enumerate(shapes)]
    pil_images = [Image.fromarray(array) for array in arrays]
    cuda_images = [torch.from_numpy(array).permute(2, 0, 1).contiguous().cuda() for array in arrays]
    return pil_images, cuda_images


def load_image_processors(checkpoint: str) -> dict:
    """The image processor of a checkpoint for each backend, and the arguments to call it with."""
    image_processors = {}
    for backend in BACKENDS:
        image_processor = AutoImageProcessor.from_pretrained(checkpoint, backend=backend.split("-")[0])
        # A model without a PIL image processor loads another backend instead
        if image_processor.backend == backend.split("-")[0]:
            call_kwargs = {"device": "cuda"} if backend == "torchvision-cuda" else {}
            image_processors[backend] = (image_processor, call_kwargs)
    return image_processors


@contextlib.contextmanager
def count_operations():
    """Count the operations CV-CUDA runs and the torchvision functions called in the meantime."""
    counts = collections.Counter()
    run_cvcuda_operator = image_processing_backends._run_cvcuda_operator
    torchvision_functions = {name: getattr(tvF, name) for name in ("resize", "normalize", "pad")}

    def counting_cvcuda_operator(operator, *args, **kwargs):
        counts[f"cvcuda.{operator.__name__}"] += 1
        return run_cvcuda_operator(operator, *args, **kwargs)

    def counting(name, function):
        def wrapper(*args, **kwargs):
            counts[f"torchvision.{name}"] += 1
            return function(*args, **kwargs)

        return wrapper

    image_processing_backends._run_cvcuda_operator = counting_cvcuda_operator
    for name, function in torchvision_functions.items():
        setattr(tvF, name, counting(name, function))
    try:
        yield counts
    finally:
        image_processing_backends._run_cvcuda_operator = run_cvcuda_operator
        for name, function in torchvision_functions.items():
            setattr(tvF, name, function)


def pixel_difference(outputs, reference) -> dict | None:
    """Largest and mean absolute difference between the first float tensors two backends return."""
    for key, value in reference.items():
        if torch.is_tensor(value) and value.is_floating_point():
            other = outputs[key]
            if other.shape != value.shape:
                return {"error": f"shapes differ: {tuple(other.shape)} vs {tuple(value.shape)}"}
            difference = (other.cpu().float() - value.cpu().float()).abs()
            return {"key": key, "max": difference.max().item(), "mean": difference.mean().item()}
    return None


def bench_model(name: str, checkpoint: str) -> dict:
    image_processors = load_image_processors(checkpoint)
    result = {
        "model": name,
        "checkpoint": checkpoint,
        "image_processor": type(image_processors["torchvision-cuda"][0]).__name__,
        "timings": [],
    }

    for sizes in IMAGE_SIZES:
        for batch_size in BATCH_SIZES:
            pil_images, cuda_images = make_images(sizes, batch_size)
            for backend, (image_processor, call_kwargs) in image_processors.items():
                on_gpu = backend in ("torchvision-cuda", "cvcuda")
                inputs = {"PIL": pil_images, **({"CUDA tensors": cuda_images} if on_gpu else {})}
                for input_kind, images in inputs.items():
                    timing = try_measure(
                        lambda: image_processor(images, return_tensors="pt", **call_kwargs),
                        on_gpu=on_gpu,
                        min_iterations=10 if on_gpu else 5,
                    )
                    result["timings"].append(
                        {"sizes": sizes, "batch_size": batch_size, "backend": backend, "input": input_kind, **timing}
                    )
            torch.cuda.empty_cache()

    # Output differences and where the operations ran, on a batch of mixed sizes
    pil_images, _ = make_images("mixed", 8)
    try:
        with count_operations() as counts:
            cvcuda_outputs = image_processors["cvcuda"][0](pil_images, return_tensors="pt")
        result["operations"] = dict(counts)
        torchvision_outputs = image_processors["torchvision-cuda"][0](pil_images, return_tensors="pt", device="cuda")
        result["difference_to_torchvision_cuda"] = pixel_difference(cvcuda_outputs, torchvision_outputs)
        if "pil" in image_processors:
            pil_outputs = image_processors["pil"][0](pil_images, return_tensors="pt")
            result["difference_to_pil"] = pixel_difference(cvcuda_outputs, pil_outputs)
            result["torchvision_cuda_difference_to_pil"] = pixel_difference(torchvision_outputs, pil_outputs)
    except Exception as error:
        result["comparison_error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"
    return result


def render(results: dict) -> str:
    def timing(model, sizes, batch_size, backend, input_kind):
        return next(
            (
                row
                for row in model["timings"]
                if (row["sizes"], row["batch_size"], row["backend"], row["input"])
                == (sizes, batch_size, backend, input_kind)
            ),
            None,
        )

    sections = []
    for sizes, description in (("mixed", "images of mixed sizes (VGA to 12 MP)"), ("1080p", "1080p images")):
        for batch_size in BATCH_SIZES:
            rows = []
            for model in results["models"]:
                cells = {backend: timing(model, sizes, batch_size, backend, "PIL") for backend in BACKENDS}
                rows.append(
                    [
                        model["model"],
                        *(format_ms(cells[backend]) for backend in BACKENDS),
                        speedup(cells["torchvision-cuda"], cells["cvcuda"]),
                        speedup(cells["torchvision-cpu"], cells["cvcuda"]),
                    ]
                )
            header = [
                "model",
                *(f"{backend} (ms)" for backend in BACKENDS),
                "vs torchvision-cuda",
                "vs torchvision-cpu",
            ]
            sections.append(
                f"### PIL inputs, batch of {batch_size}, {description}\n\n"
                "Time for one call of the image processor, including the conversion of the PIL images and their "
                "upload to the GPU.\n\n" + markdown_table(header, rows)
            )

    for sizes, description in (("mixed", "images of mixed sizes"), ("1080p", "1080p images")):
        rows = []
        for model in results["models"]:
            for batch_size in BATCH_SIZES:
                torchvision_cell = timing(model, sizes, batch_size, "torchvision-cuda", "CUDA tensors")
                cvcuda_cell = timing(model, sizes, batch_size, "cvcuda", "CUDA tensors")
                rows.append(
                    [
                        model["model"],
                        batch_size,
                        format_ms(torchvision_cell),
                        format_ms(cvcuda_cell),
                        speedup(torchvision_cell, cvcuda_cell),
                    ]
                )
        header = ["model", "batch", "torchvision-cuda (ms)", "cvcuda (ms)", "speedup"]
        sections.append(
            f"### uint8 tensors already on the GPU, {description}\n\n"
            "Only the image operations: no decoding, conversion or upload.\n\n" + markdown_table(header, rows)
        )

    def difference(value):
        if value is None:
            return "–"
        if "error" in value:
            return value["error"]
        return f"{value['max']:.3f} / {value['mean']:.1e}"

    rows = []
    for model in results["models"]:
        operations = model.get("operations", {})
        on_cvcuda = sum(count for name, count in operations.items() if name.startswith("cvcuda."))
        on_torchvision = ", ".join(
            f"{name.split('.')[1]} x{count}" for name, count in sorted(operations.items()) if name.startswith("torch")
        )
        rows.append(
            [
                model["model"],
                model["image_processor"],
                difference(model.get("difference_to_torchvision_cuda")),
                difference(model.get("difference_to_pil")),
                difference(model.get("torchvision_cuda_difference_to_pil")),
                on_cvcuda,
                on_torchvision or "none",
            ]
        )
    header = [
        "model",
        "image processor",
        "cvcuda vs torchvision-cuda (max / mean)",
        "cvcuda vs PIL",
        "torchvision-cuda vs PIL",
        "CV-CUDA operations",
        "torchvision calls left",
    ]
    sections.append(
        "### Output differences and operation routing, batch of 8 images of mixed sizes\n\n"
        "Absolute differences of the normalized pixel values. The last two columns count, for one call of the "
        "CV-CUDA image processor, the operations that ran on CV-CUDA and the torchvision resize, normalize and pad "
        "calls that remained.\n\n" + markdown_table(header, rows)
    )
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="results_processors.json", help="Where to write the results as JSON.")
    parser.add_argument("--models", nargs="*", default=list(CHECKPOINTS), help="Names of the models to benchmark.")
    args = parser.parse_args()

    results = {"environment": environment(), "models": []}
    for name in args.models:
        print(f"Benchmarking {name}...", flush=True)
        try:
            results["models"].append(bench_model(name, CHECKPOINTS[name]))
        except Exception as error:
            print(f"  skipped: {type(error).__name__}: {error}", flush=True)
            results.setdefault("skipped", {})[name] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
        torch.cuda.empty_cache()

    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)
    markdown = render(results)
    with open(args.output.replace(".json", ".md"), "w", encoding="utf-8") as output_file:
        output_file.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
