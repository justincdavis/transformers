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
