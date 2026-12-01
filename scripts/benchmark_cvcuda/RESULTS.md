# CV-CUDA image processing backend: benchmark results

Measurements for the experimental `backend="cvcuda"` image processing backend, against the existing backends.
Everything here is produced by the two scripts in this directory; the raw numbers are in `results_ops.json` and
`results_processors.json`.

> This directory is for assessing the backend on the fork. It is not meant to be part of an upstream pull request.

## Summary

Measured on one laptop GPU under WSL2 (details below). Rerun on a datacenter GPU before quoting these upstream.

- **Image operations on the GPU are faster with CV-CUDA.** With images already on the GPU, a full image processor
  call is 1.6x to 4.2x faster than the torchvision backend on the same GPU for a batch of 8 (median 2.7x), and
  1.3x to 2.2x faster for a single 1080p image.
- **End to end from PIL images, the two GPU backends are about level** (median 1.06x to 1.30x, range 0.84x to
  1.91x). For a batch of 8, a call takes 53 to 218 ms from PIL images and 1 to 32 ms from tensors already on the
  GPU: converting and uploading the images dominates, so the faster operations barely show. The gain needs images
  that are already on the GPU: GPU decoding, video frames, or a pipeline that keeps tensors on the device.
- **A single small image is not faster.** For one 480x640 image already on the GPU, CV-CUDA is 0.64x to 1.31x
  (median 0.89x) of the torchvision backend, a difference of about 0.1 ms. A CV-CUDA operator costs more to launch
  than a PyTorch elementwise operation, which decides such small inputs.
- **Resizing is where the gain is.** 3.2x to 7.9x faster for batches of 8 and more, 1.8x to 4.7x for one 1080p or
  4K image, and 1.1x to 1.5x for one 480p image. An earlier run measured 0.86x to 2.0x for that last case: at
  0.1 ms per call, treat it as level. CV-CUDA resizes uint8 without a float copy: 32 1080p images take 9 MB of
  extra GPU memory instead of 778 MB.
- **Normalization is slower for one image and faster for large batches.** 0.56x to 0.82x for a single image
  (0.02 to 0.07 ms slower), 0.78x to 1.28x for 8 images, and for 32 images 1.6x with per-channel statistics and
  2.1x to 3.0x when all channels share them, where one kernel converts and normalizes.
- **Lanczos resizing is correct on the GPU.** The torchvision backend replaces Lanczos by bicubic on a GPU. CV-CUDA
  applies the filter Pillow uses: SmolVLM's pixel values are within 0.016 of the PIL backend (mean 2.5e-6), against
  0.055 (mean 5.4e-3) for the torchvision backend on a GPU. It is 27x to 160x faster than Pillow and 6x to 28x
  faster than torchvision's Lanczos, both of which run on the CPU.
- **Outputs match the torchvision backend.** For the other seven models, pixel values are within one intensity
  level (at most 0.018 after normalization, mean below 3e-6) of the torchvision backend on the same GPU.
- **Cropping and padding are rightly left on torchvision.** A crop is a view in PyTorch (about 0.01 ms) and a copy
  in CV-CUDA (0.05 to 0.14 ms); padding is 0.5x to 1.1x.

## What is and is not accelerated

`CvcudaBackend` runs `resize` and `rescale_and_normalize` on CV-CUDA. In the eight image processors below, every
resize and normalization went through CV-CUDA. The only torchvision calls left were the `tvF.pad` calls LLaVA-NeXT
and LLaVA-OneVision make directly. Image processors that resize with torchvision or PyTorch functions directly,
such as `phi4_multimodal` and `kosmos2_5`, are not accelerated for those calls; they still run, on PyTorch.

## Environment

| | |
|---|---|
| GPU | NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU, 8.0 GB, driver 597.01 |
| CPU | Intel(R) Core(TM) Ultra 7 265H (16 PyTorch threads) |
| OS | Linux 6.18.33.1-microsoft-standard-WSL2 |
| Python | 3.11.15 |
| PyTorch | 2.15.0+cu132 (CUDA 13.2) |
| torchvision | 0.29.2 |
| CV-CUDA | 0.19.0 (`cvcuda-cu13`) |
| Pillow | 13.0.0 |
| transformers | commit `7d59de5254` of this branch |

## Method

- Times are the median of at least 10 calls (5 on the CPU) after a warm-up, over at least one second, with
  `torch.cuda.synchronize()` after every GPU call. The JSON files also hold the 10th and 90th percentiles.
- Images are synthetic, with smooth structure and noise. The content does not change the cost of these operations.
- "Peak MB" is the GPU memory PyTorch allocated on top of the inputs. CV-CUDA writes into tensors allocated by
  PyTorch, so its outputs are counted, but not the scratch memory of its kernels.
- Image processors are loaded with `AutoImageProcessor.from_pretrained(checkpoint, backend=...)` from the
  preprocessing configuration of published checkpoints: `openai/clip-vit-large-patch14-336`,
  `google/siglip-so400m-patch14-384`, `llava-hf/llava-v1.6-mistral-7b-hf`,
  `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`, `Qwen/Qwen2-VL-2B-Instruct`, `HuggingFaceTB/SmolVLM-Instruct`,
  `OpenGVLab/InternVL3-1B-hf` and `mistral-community/pixtral-12b`.
- "Mixed sizes" cycles through 480x640, 768x1024, 1080x1920, 4032x3024, 1200x800, 2160x3840, 600x600 and
  1536x2048, so a batch of 1 is a single 480x640 image.
- Timings below one millisecond vary by tens of percent between runs on this machine.

To reproduce, from the root of the repository:

```bash
python scripts/benchmark_cvcuda/bench_ops.py --output scripts/benchmark_cvcuda/results_ops.json
python scripts/benchmark_cvcuda/bench_processors.py --output scripts/benchmark_cvcuda/results_processors.json
```

## Image processors

### PIL inputs, batch of 1, images of mixed sizes (VGA to 12 MP)

Time for one call of the image processor, including the conversion of the PIL images and their upload to the GPU.

| model | pil (ms) | torchvision-cpu (ms) | torchvision-cuda (ms) | cvcuda (ms) | vs torchvision-cuda | vs torchvision-cpu |
|---|---|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | 3.66 | 22.46 | 4.77 | 4.34 | 1.10x | 5.17x |
| SigLIP so400m-384 | 3.98 | 18.27 | 4.77 | 5.70 | 0.84x | 3.20x |
| LLaVA-NeXT | 20.61 | 120.12 | 6.92 | 5.55 | 1.25x | 21.65x |
| LLaVA-OneVision | 24.98 | 130.04 | 5.12 | 5.03 | 1.02x | 25.83x |
| Qwen2-VL | 8.44 | 20.80 | 4.73 | 4.20 | 1.12x | 4.95x |
| SmolVLM | 77.90 | 360.82 | 6.19 | 4.91 | 1.26x | 73.52x |
| InternVL3 | 5.52 | 18.70 | 4.11 | 4.15 | 0.99x | 4.51x |
| Pixtral | 4.24 | 20.52 | 4.04 | 4.25 | 0.95x | 4.82x |

### PIL inputs, batch of 8, images of mixed sizes (VGA to 12 MP)

Time for one call of the image processor, including the conversion of the PIL images and their upload to the GPU.

| model | pil (ms) | torchvision-cpu (ms) | torchvision-cuda (ms) | cvcuda (ms) | vs torchvision-cuda | vs torchvision-cpu |
|---|---|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | 285.89 | 344.95 | 144.00 | 142.13 | 1.01x | 2.43x |
| SigLIP so400m-384 | 271.04 | 336.59 | 217.53 | 148.45 | 1.47x | 2.27x |
| LLaVA-NeXT | 555.54 | 1288.32 | 134.15 | 119.97 | 1.12x | 10.74x |
| LLaVA-OneVision | 1111.64 | 2631.66 | 112.01 | 129.85 | 0.86x | 20.27x |
| Qwen2-VL | 1203.12 | 493.10 | 141.33 | 135.87 | 1.04x | 3.63x |
| SmolVLM | 1164.19 | 4216.45 | 144.43 | 132.95 | 1.09x | 31.71x |
| InternVL3 | 323.03 | 297.82 | 205.00 | 122.95 | 1.67x | 2.42x |
| Pixtral | 356.54 | 395.99 | 95.85 | 90.21 | 1.06x | 4.39x |

### PIL inputs, batch of 1, 1080p images

Time for one call of the image processor, including the conversion of the PIL images and their upload to the GPU.

| model | pil (ms) | torchvision-cpu (ms) | torchvision-cuda (ms) | cvcuda (ms) | vs torchvision-cuda | vs torchvision-cpu |
|---|---|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | 19.36 | 29.70 | 8.66 | 8.43 | 1.03x | 3.52x |
| SigLIP so400m-384 | 16.49 | 28.61 | 14.27 | 7.91 | 1.80x | 3.62x |
| LLaVA-NeXT | 52.39 | 175.24 | 14.70 | 10.75 | 1.37x | 16.31x |
| LLaVA-OneVision | 79.20 | 331.05 | 10.06 | 10.72 | 0.94x | 30.88x |
| Qwen2-VL | 81.74 | 32.80 | 9.68 | 7.89 | 1.23x | 4.16x |
| SmolVLM | 88.46 | 480.65 | 13.81 | 11.53 | 1.20x | 41.68x |
| InternVL3 | 18.48 | 21.63 | 13.92 | 7.99 | 1.74x | 2.71x |
| Pixtral | 27.73 | 52.42 | 15.12 | 7.90 | 1.91x | 6.64x |

### PIL inputs, batch of 8, 1080p images

Time for one call of the image processor, including the conversion of the PIL images and their upload to the GPU.

| model | pil (ms) | torchvision-cpu (ms) | torchvision-cuda (ms) | cvcuda (ms) | vs torchvision-cuda | vs torchvision-cpu |
|---|---|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | 152.61 | 232.60 | 62.50 | 59.22 | 1.06x | 3.93x |
| SigLIP so400m-384 | 148.50 | 218.46 | 71.29 | 59.82 | 1.19x | 3.65x |
| LLaVA-NeXT | 401.32 | 1078.85 | 77.02 | 70.52 | 1.09x | 15.30x |
| LLaVA-OneVision | 794.48 | 3191.47 | 80.79 | 76.59 | 1.05x | 41.67x |
| Qwen2-VL | 660.39 | 341.08 | 78.87 | 76.71 | 1.03x | 4.45x |
| SmolVLM | 991.10 | 3210.36 | 99.09 | 74.83 | 1.32x | 42.90x |
| InternVL3 | 164.86 | 216.35 | 60.32 | 52.86 | 1.14x | 4.09x |
| Pixtral | 267.15 | 277.52 | 62.02 | 56.70 | 1.09x | 4.89x |

### uint8 tensors already on the GPU, images of mixed sizes

Only the image operations: no decoding, conversion or upload.

| model | batch | torchvision-cuda (ms) | cvcuda (ms) | speedup |
|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | 1 | 0.25 | 0.34 | 0.72x |
| CLIP ViT-L/14-336 (LLaVA-1.5) | 8 | 7.65 | 1.83 | 4.19x |
| SigLIP so400m-384 | 1 | 0.23 | 0.26 | 0.90x |
| SigLIP so400m-384 | 8 | 7.71 | 1.91 | 4.03x |
| LLaVA-NeXT | 1 | 0.64 | 0.73 | 0.88x |
| LLaVA-NeXT | 8 | 16.86 | 6.34 | 2.66x |
| LLaVA-OneVision | 1 | 0.65 | 0.65 | 1.01x |
| LLaVA-OneVision | 8 | 28.37 | 13.37 | 2.12x |
| Qwen2-VL | 1 | 0.36 | 0.39 | 0.92x |
| Qwen2-VL | 8 | 25.74 | 13.91 | 1.85x |
| SmolVLM | 1 | 2.13 | 1.63 | 1.31x |
| SmolVLM | 8 | 28.44 | 12.54 | 2.27x |
| InternVL3 | 1 | 0.29 | 0.37 | 0.79x |
| InternVL3 | 8 | 7.26 | 2.06 | 3.52x |
| Pixtral | 1 | 0.20 | 0.32 | 0.64x |
| Pixtral | 8 | 8.45 | 3.09 | 2.74x |

### uint8 tensors already on the GPU, 1080p images

Only the image operations: no decoding, conversion or upload.

| model | batch | torchvision-cuda (ms) | cvcuda (ms) | speedup |
|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | 1 | 0.58 | 0.33 | 1.76x |
| CLIP ViT-L/14-336 (LLaVA-1.5) | 8 | 4.61 | 1.41 | 3.27x |
| SigLIP so400m-384 | 1 | 0.55 | 0.25 | 2.20x |
| SigLIP so400m-384 | 8 | 4.15 | 1.02 | 4.06x |
| LLaVA-NeXT | 1 | 1.23 | 0.59 | 2.08x |
| LLaVA-NeXT | 8 | 9.39 | 4.93 | 1.90x |
| LLaVA-OneVision | 1 | 1.73 | 1.26 | 1.38x |
| LLaVA-OneVision | 8 | 12.63 | 8.17 | 1.55x |
| Qwen2-VL | 1 | 1.76 | 0.85 | 2.07x |
| Qwen2-VL | 8 | 21.84 | 9.99 | 2.19x |
| SmolVLM | 1 | 3.26 | 1.55 | 2.10x |
| SmolVLM | 8 | 32.38 | 11.65 | 2.78x |
| InternVL3 | 1 | 0.62 | 0.32 | 1.97x |
| InternVL3 | 8 | 4.42 | 1.30 | 3.41x |
| Pixtral | 1 | 0.81 | 0.63 | 1.30x |
| Pixtral | 8 | 7.73 | 2.81 | 2.75x |

### Output differences and operation routing, batch of 8 images of mixed sizes

Absolute differences of the normalized pixel values. The last two columns count, for one call of the CV-CUDA image processor, the operations that ran on CV-CUDA and the torchvision resize, normalize and pad calls that remained.

| model | image processor | cvcuda vs torchvision-cuda (max / mean) | cvcuda vs PIL | torchvision-cuda vs PIL | CV-CUDA operations | torchvision calls left |
|---|---|---|---|---|---|---|
| CLIP ViT-L/14-336 (LLaVA-1.5) | CLIPImageProcessor | 0.015 / 8.9e-07 | 0.015 / 1.8e-03 | 0.015 / 1.8e-03 | 18 | none |
| SigLIP so400m-384 | SiglipImageProcessor | 0.008 / 2.7e-07 | 0.008 / 1.0e-03 | 0.008 / 1.0e-03 | 9 | none |
| LLaVA-NeXT | LlavaNextImageProcessor | 0.015 / 9.3e-07 | 0.030 / 1.6e-03 | 0.030 / 1.6e-03 | 32 | pad x8 |
| LLaVA-OneVision | LlavaOnevisionImageProcessor | 0.008 / 1.7e-07 | 0.016 / 3.9e-04 | 0.016 / 3.9e-04 | 21 | pad x8 |
| Qwen2-VL | Qwen2VLImageProcessor | 0.015 / 2.7e-06 | 0.043 / 1.6e-03 | 0.043 / 1.6e-03 | 23 | none |
| SmolVLM | Idefics3ImageProcessor | 0.055 / 5.4e-03 | 0.016 / 2.5e-06 | 0.055 / 5.4e-03 | 16 | none |
| InternVL3 | GotOcr2ImageProcessor | 0.018 / 1.1e-06 | 0.035 / 2.5e-03 | 0.035 / 2.5e-03 | 10 | none |
| Pixtral | PixtralImageProcessor | 0.015 / 2.5e-07 | 0.030 / 1.0e-03 | 0.030 / 1.0e-03 | 18 | none |

## Operations

### GPU operations: torchvision on CUDA vs CV-CUDA

| operation | input (uint8) | output | torchvision-cuda (ms) | cvcuda (ms) | speedup | torchvision peak MB | cvcuda peak MB |
|---|---|---|---|---|---|---|---|
| resize bilinear | 1 x 480p | 224x224 | 0.17 | 0.14 | 1.19x | 4 | 0 |
| resize bilinear | 1 x 480p | 448x448 | 0.15 | 0.13 | 1.12x | 6 | 1 |
| resize bilinear | 8 x 480p | 224x224 | 0.45 | 0.12 | 3.89x | 33 | 1 |
| resize bilinear | 8 x 480p | 448x448 | 0.73 | 0.15 | 4.78x | 46 | 5 |
| resize bilinear | 32 x 480p | 224x224 | 1.53 | 0.42 | 3.60x | 131 | 9 |
| resize bilinear | 32 x 480p | 448x448 | 3.37 | 0.79 | 4.25x | 186 | 37 |
| resize bilinear | 1 x 1080p | 224x224 | 0.22 | 0.12 | 1.83x | 25 | 0 |
| resize bilinear | 1 x 1080p | 448x448 | 0.28 | 0.14 | 1.95x | 26 | 1 |
| resize bilinear | 8 x 1080p | 224x224 | 1.97 | 0.46 | 4.31x | 195 | 2 |
| resize bilinear | 8 x 1080p | 448x448 | 2.37 | 0.65 | 3.64x | 208 | 9 |
| resize bilinear | 32 x 1080p | 224x224 | 7.91 | 1.40 | 5.65x | 778 | 9 |
| resize bilinear | 32 x 1080p | 448x448 | 9.35 | 1.96 | 4.77x | 834 | 37 |
| resize bilinear | 1 x 4K | 224x224 | 1.35 | 0.52 | 2.62x | 95 | 0 |
| resize bilinear | 1 x 4K | 448x448 | 1.08 | 0.23 | 4.71x | 97 | 1 |
| resize bilinear | 8 x 4K | 224x224 | 10.18 | 3.23 | 3.15x | 765 | 2 |
| resize bilinear | 8 x 4K | 448x448 | 8.36 | 1.59 | 5.25x | 778 | 9 |
| resize bicubic | 1 x 480p | 224x224 | 0.12 | 0.08 | 1.54x | 4 | 0 |
| resize bicubic | 1 x 480p | 448x448 | 0.16 | 0.12 | 1.30x | 6 | 1 |
| resize bicubic | 8 x 480p | 224x224 | 0.61 | 0.15 | 4.17x | 33 | 1 |
| resize bicubic | 8 x 480p | 448x448 | 1.04 | 0.24 | 4.27x | 46 | 9 |
| resize bicubic | 32 x 480p | 224x224 | 2.40 | 0.57 | 4.21x | 131 | 5 |
| resize bicubic | 32 x 480p | 448x448 | 5.20 | 0.98 | 5.32x | 186 | 37 |
| resize bicubic | 1 x 1080p | 224x224 | 0.47 | 0.21 | 2.26x | 25 | 0 |
| resize bicubic | 1 x 1080p | 448x448 | 0.47 | 0.14 | 3.41x | 26 | 1 |
| resize bicubic | 8 x 1080p | 224x224 | 3.98 | 1.13 | 3.51x | 195 | 2 |
| resize bicubic | 8 x 1080p | 448x448 | 3.82 | 0.67 | 5.69x | 208 | 9 |
| resize bicubic | 32 x 1080p | 224x224 | 15.42 | 4.31 | 3.58x | 778 | 9 |
| resize bicubic | 32 x 1080p | 448x448 | 15.68 | 2.30 | 6.80x | 834 | 37 |
| resize bicubic | 1 x 4K | 224x224 | 2.46 | 0.93 | 2.66x | 95 | 0 |
| resize bicubic | 1 x 4K | 448x448 | 1.99 | 0.64 | 3.10x | 97 | 1 |
| resize bicubic | 8 x 4K | 224x224 | 19.10 | 5.17 | 3.69x | 765 | 2 |
| resize bicubic | 8 x 4K | 448x448 | 15.81 | 4.43 | 3.57x | 778 | 9 |
| resize bicubic | 1 x 224x224 | 448x448 | 0.19 | 0.14 | 1.31x | 3 | 1 |
| resize bicubic | 8 x 224x224 | 448x448 | 0.72 | 0.14 | 5.23x | 23 | 9 |
| resize bicubic | 32 x 224x224 | 448x448 | 4.02 | 0.51 | 7.92x | 92 | 37 |
| rescale+normalize, per-channel (CLIP) | 1 x 224x224 | float32 | 0.11 | 0.18 | 0.60x | 1 | 1 |
| rescale+normalize, per-channel (CLIP) | 1 x 448x448 | float32 | 0.08 | 0.10 | 0.82x | 2 | 2 |
| rescale+normalize, per-channel (CLIP) | 8 x 224x224 | float32 | 0.09 | 0.12 | 0.78x | 5 | 5 |
| rescale+normalize, per-channel (CLIP) | 8 x 448x448 | float32 | 0.23 | 0.23 | 1.03x | 18 | 18 |
| rescale+normalize, per-channel (CLIP) | 32 x 224x224 | float32 | 0.24 | 0.14 | 1.62x | 18 | 18 |
| rescale+normalize, per-channel (CLIP) | 32 x 448x448 | float32 | 1.40 | 0.89 | 1.58x | 74 | 74 |
| rescale+normalize, uniform (SigLIP) | 1 x 224x224 | float32 | 0.09 | 0.12 | 0.81x | 1 | 1 |
| rescale+normalize, uniform (SigLIP) | 1 x 448x448 | float32 | 0.07 | 0.13 | 0.56x | 2 | 2 |
| rescale+normalize, uniform (SigLIP) | 8 x 224x224 | float32 | 0.10 | 0.08 | 1.15x | 5 | 5 |
| rescale+normalize, uniform (SigLIP) | 8 x 448x448 | float32 | 0.23 | 0.18 | 1.28x | 18 | 18 |
| rescale+normalize, uniform (SigLIP) | 32 x 224x224 | float32 | 0.24 | 0.12 | 2.06x | 18 | 37 |
| rescale+normalize, uniform (SigLIP) | 32 x 448x448 | float32 | 1.41 | 0.48 | 2.95x | 74 | 148 |
| center crop | 1 x 448x448 | 336x336 | 0.01 | 0.09 | 0.06x | 0 | 0 |
| pad (constant) | 1 x 448x448 | 448x672 | 0.05 | 0.10 | 0.48x | 1 | 0 |
| center crop | 8 x 448x448 | 336x336 | 0.01 | 0.05 | 0.15x | 0 | 0 |
| pad (constant) | 8 x 448x448 | 448x672 | 0.13 | 0.20 | 0.65x | 7 | 0 |
| center crop | 32 x 448x448 | 336x336 | 0.01 | 0.14 | 0.08x | 0 | 0 |
| pad (constant) | 32 x 448x448 | 448x672 | 0.39 | 0.35 | 1.10x | 28 | 0 |

### Lanczos resize: the actual filter on a CPU vs CV-CUDA on the GPU

The torchvision backend has no Lanczos filter on a GPU (it uses bicubic there), so the baselines are the CPU implementations.

| input (uint8) | output | PIL, CPU (ms) | torchvision, CPU (ms) | cvcuda (ms) | speedup vs PIL | speedup vs torchvision CPU |
|---|---|---|---|---|---|---|
| 1 x 480p | 384x384 | 2.81 | 0.67 | 0.10 | 26.82x | 6.44x |
| 8 x 480p | 384x384 | 25.36 | 4.87 | 0.21 | 119.78x | 23.01x |
| 1 x 1080p | 384x384 | 14.09 | 2.95 | 0.21 | 65.79x | 13.76x |
| 8 x 1080p | 384x384 | 121.22 | 21.05 | 0.76 | 160.51x | 27.87x |
| 1 x 4K | 384x384 | 45.25 | 11.13 | 0.49 | 91.98x | 22.63x |
| 8 x 4K | 384x384 | 361.62 | 90.76 | 3.25 | 111.34x | 27.95x |
