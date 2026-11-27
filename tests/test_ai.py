"""Tests for the AI engine wiring (no torch / no model download needed).

These tests check the model registry, the 4K fit logic, and the error
messages -- not actual AI inference, which needs PyTorch + GPU and is
tested manually on a GPU machine.
"""

import unittest
from pathlib import Path

from PIL import Image

from imageupscaller.ai import AI_MODELS, _fit_to_target, list_ai_models
from imageupscaller.cli import build_parser


class TestAIModelRegistry(unittest.TestCase):
    def test_all_models_are_4x_landscape(self):
        self.assertEqual(
            set(AI_MODELS),
            {
                "realesrgan-x4plus",
                "realesrgan-general-x4v3",
                "swinir-m-real",
                "swinir-l-real",
            },
        )
        for name, info in AI_MODELS.items():
            self.assertEqual(info["scale"], 4, name)
            self.assertTrue(info["url"].startswith("https://github.com/"), name)
            self.assertTrue(info["filename"].endswith(".pth"), name)

    def test_no_face_models(self):
        # Landscape focus: no GFPGAN / face restoration models.
        for name in AI_MODELS:
            self.assertNotIn("face", name)
            self.assertNotIn("gfpgan", name)

    def test_list_models(self):
        text = list_ai_models()
        for name in AI_MODELS:
            self.assertIn(name, text)


class TestAIFitToTarget(unittest.TestCase):
    def test_4x_landscape_fits_4k(self):
        # 960x540 x4 = 3840x2160 exactly.
        img = Image.new("RGB", (3840, 2160), (10, 20, 30))
        self.assertEqual(_fit_to_target(img).size, (3840, 2160))

    def test_4x_portrait_fits_inside_4k(self):
        img = Image.new("RGB", (2160, 3840), (10, 20, 30))
        out = _fit_to_target(img, mode="fit")
        self.assertEqual(out.size, (1215, 2160))

    def test_fill_is_exact_4k(self):
        img = Image.new("RGB", (2000, 2000), (10, 20, 30))
        out = _fit_to_target(img, mode="fill")
        self.assertEqual(out.size, (3840, 2160))


class TestCLI_AI(unittest.TestCase):
    def test_ai_model_choices(self):
        args = build_parser().parse_args(
            ["foto.jpg", "--engine", "ai", "--ai-model", "swinir-m-real", "--tile", "400"]
        )
        self.assertEqual(args.ai_model, "swinir-m-real")
        self.assertEqual(args.tile, 400)

    def test_list_ai_models_needs_no_input(self):
        args = build_parser().parse_args(["--list-ai-models"])
        self.assertTrue(args.list_ai_models)
        self.assertIsNone(args.input)


if __name__ == "__main__":
    unittest.main()
