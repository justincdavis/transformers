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

import importlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from parameterized import parameterized

from transformers import AutoImageProcessor, AutoProcessor
from transformers.image_utils import PILImageResampling, SizeDict
from transformers.testing_utils import require_cvcuda, require_torch, require_vision
from transformers.utils import is_torch_available, is_torchvision_available, is_vision_available

from ..test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_torch_available():
    import torch

if is_vision_available():
    from PIL import Image

if is_torchvision_available():
    from transformers.image_processing_backends import CvcudaBackend, TorchvisionBackend, get_cvcuda_class


# Image processors of vision-language models, to compare with the torchvision backend running on the same device
VLM_IMAGE_PROCESSORS = [
    "aria",
    "blip",
    "chameleon",
    "clip",
    "cohere2_vision",
    "deepseek_vl",
    "fuyu",
    "gemma3",
    "glm4v",
    "got_ocr2",
    "idefics2",
    "janus",
    "lfm2_vl",
    "llava",
    "llava_next",
    "llava_onevision",
    "mllama",
    "ovis2",
    "phi4_multimodal",
    "pixtral",
    "qwen2_vl",
    "siglip",
    "siglip2",
]

# These resize with a Lanczos filter, which only the PIL and CV-CUDA backends have on every device
LANCZOS_VLM_IMAGE_PROCESSORS = ["idefics3", "smolvlm"]


def get_image_processor_tester(model_name):
    """Instantiate the `ImageProcessingTester` of a model, which holds a small configuration and inputs for it."""
    module = importlib.import_module(f"tests.models.{model_name}.test_image_processing_{model_name}")
    tester_class = next(
        value
        for _, value in inspect.getmembers(module, inspect.isclass)
        if issubclass(value, ImageProcessingTester) and value.__module__ == module.__name__
    )
    return tester_class(parent=None)


@require_torch
@require_vision
@require_cvcuda
class CvcudaBackendTest(unittest.TestCase):
    # A resized uint8 pixel is at most one level away from the torchvision one, which normalization scales up
    backend_equivalence_atol = 5e-2
    backend_equivalence_mean_atol = 1e-3

    _assert_tensors_equivalence = ImageProcessingTestMixin._assert_tensors_equivalence
    _assert_values_equivalence = ImageProcessingTestMixin._assert_values_equivalence
    _assert_encodings_equivalence = ImageProcessingTestMixin._assert_encodings_equivalence

    def setUp(self):
        np.random.seed(0)
        torch.manual_seed(0)
        self.torchvision_backend = TorchvisionBackend()
        self.cvcuda_backend = CvcudaBackend()

    def test_auto_image_processor(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            json.dump(
                {"image_processor_type": "CLIPImageProcessor", "processor_class": "CLIPProcessor"},
                open(Path(tmpdirname) / "preprocessor_config.json", "w", encoding="utf-8"),
            )
            json.dump({"model_type": "clip"}, open(Path(tmpdirname) / "config.json", "w", encoding="utf-8"))
            image_processor = AutoImageProcessor.from_pretrained(tmpdirname, backend="cvcuda")

        self.assertEqual(image_processor.backend, "cvcuda")
        image = Image.fromarray(np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8))
        # Images are processed on a GPU without asking for it, and never on a CPU
        self.assertEqual(image_processor(image, return_tensors="pt").pixel_values.device.type, "cuda")
        with self.assertRaises(ValueError):
            image_processor(image, device="cpu")

    def test_auto_processor(self):
        processor = AutoProcessor.from_pretrained(
            "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", preprocessor_backend="cvcuda"
        )
        self.assertEqual(processor.image_processor.backend, "cvcuda")
        self.assertEqual(processor.tokenizer.backend, "tokenizers")

        image = Image.fromarray(np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8))
        inputs = processor(images=image, text="<image>", return_tensors="pt")
        self.assertEqual(inputs.pixel_values.device.type, "cuda")
        self.assertEqual(inputs.input_ids.device.type, "cpu")

    def test_resize_matches_torchvision(self):
        sizes = [
            SizeDict(height=50, width=60),
            SizeDict(height=300, width=240),
            SizeDict(shortest_edge=40),
            SizeDict(shortest_edge=40, longest_edge=50),
            SizeDict(max_height=45, max_width=45),
        ]
        # Single images, batches, videos, and the channel counts CV-CUDA handles
        for shape in [(3, 100, 150), (2, 3, 100, 150), (2, 4, 3, 100, 150), (2, 1, 100, 150), (2, 4, 100, 150)]:
            for dtype in [torch.uint8, torch.float32]:
                images = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda").to(dtype)
                for resample in [PILImageResampling.BILINEAR, PILImageResampling.BICUBIC, PILImageResampling.NEAREST]:
                    for size in sizes:
                        expected = self.torchvision_backend.resize(images, size, resample=resample)
                        resized = self.cvcuda_backend.resize(images, size, resample=resample)
                        self.assertEqual(resized.dtype, expected.dtype)
                        self.assertTrue(resized.is_contiguous())
                        torch.testing.assert_close(resized.float(), expected.float(), atol=1, rtol=0)

    def test_resize_lanczos_matches_pil(self):
        image = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
        for height, width in [(48, 64), (200, 300)]:
            expected = np.array(Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS))
            resized = self.cvcuda_backend.resize(
                torch.from_numpy(image).permute(2, 0, 1).cuda(),
                SizeDict(height=height, width=width),
                resample=PILImageResampling.LANCZOS,
            )
            difference = (resized.permute(1, 2, 0).cpu().float() - torch.from_numpy(expected).float()).abs()
            # Rounding differs from Pillow on a few pixels, where the bicubic filter used by torchvision on a GPU
            # is several levels away on average
            self.assertLessEqual(difference.max().item(), 2)
            self.assertLessEqual(difference.mean().item(), 1e-2)

    def test_resize_falls_back_to_torchvision(self):
        size = SizeDict(height=32, width=48)
        unsupported_images = [
            torch.randint(0, 256, (2, 2, 64, 64), dtype=torch.uint8, device="cuda"),
            torch.rand((2, 3, 64, 64), dtype=torch.float64, device="cuda"),
            torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8),
        ]
        for images in unsupported_images:
            expected = self.torchvision_backend.resize(images, size, resample=PILImageResampling.BICUBIC)
            resized = self.cvcuda_backend.resize(images, size, resample=PILImageResampling.BICUBIC)
            self.assertTrue(torch.equal(resized, expected))

    def test_rescale_and_normalize_matches_torchvision(self):
        statistics = [
            ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            # The same statistics for every channel take a different path
            ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            (0.5, 0.25),
        ]
        for shape in [(2, 3, 64, 80), (2, 4, 3, 64, 80)]:
            for dtype in [torch.uint8, torch.float32]:
                images = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda").to(dtype)
                for image_mean, image_std in statistics:
                    for do_rescale, do_normalize in [(True, True), (False, True), (True, False), (False, False)]:
                        args = (do_rescale, 1 / 255, do_normalize, image_mean, image_std)
                        original_images = images.clone()
                        expected = self.torchvision_backend.rescale_and_normalize(images, *args)
                        normalized = self.cvcuda_backend.rescale_and_normalize(images, *args)
                        self.assertEqual(normalized.dtype, expected.dtype)
                        self.assertTrue(normalized.is_contiguous())
                        self.assertTrue(torch.equal(images, original_images))
                        torch.testing.assert_close(normalized, expected, atol=1e-5, rtol=1e-5)

    @parameterized.expand(VLM_IMAGE_PROCESSORS)
    def test_vlm_image_processor_matches_torchvision(self, model_name):
        tester = get_image_processor_tester(model_name)
        torchvision_class = tester.image_processing_classes["torchvision"]
        image_processor_dict = tester.prepare_image_processor_dict()
        inputs = tester.prepare_processor_inputs()

        expected = torchvision_class(**image_processor_dict)(**inputs, device="cuda", return_tensors="pt")
        encoding = get_cvcuda_class(torchvision_class)(**image_processor_dict)(**inputs, return_tensors="pt")
        self._assert_encodings_equivalence(
            expected.to("cpu"), encoding.to("cpu"), "torchvision", "cvcuda", atol=self.backend_equivalence_atol
        )

    @parameterized.expand(LANCZOS_VLM_IMAGE_PROCESSORS)
    def test_lanczos_vlm_image_processor_matches_pil(self, model_name):
        tester = get_image_processor_tester(model_name)
        image_processor_dict = tester.prepare_image_processor_dict()
        inputs = tester.prepare_processor_inputs()

        expected = tester.image_processing_classes["pil"](**image_processor_dict)(**inputs, return_tensors="pt")
        cvcuda_class = get_cvcuda_class(tester.image_processing_classes["torchvision"])
        encoding = cvcuda_class(**image_processor_dict)(**inputs, return_tensors="pt")
        self._assert_encodings_equivalence(
            expected.to("cpu"), encoding.to("cpu"), "pil", "cvcuda", atol=self.backend_equivalence_atol
        )
