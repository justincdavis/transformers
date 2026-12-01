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
