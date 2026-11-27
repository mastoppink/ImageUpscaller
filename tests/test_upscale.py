"""Tests for ImageUpscaller. Run with: python -m unittest discover -s tests -v"""

import unittest
from pathlib import Path

from PIL import Image

from imageupscaller.upscale import compute_target_size, upscale_image


def _make_test_image(path: Path, size=(640, 360)) -> None:
    img = Image.new("RGB", size, (20, 40, 80))
    # Add some shapes / edges so sharpening has something to work on.
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 300, 200], fill=(220, 180, 60), outline=(255, 255, 255), width=3)
    draw.ellipse([350, 80, 550, 280], fill=(60, 180, 120), outline=(255, 255, 255), width=3)
    draw.line([0, 0, size[0], size[1]], fill=(255, 255, 255), width=2)
    img.save(path)


class TestTargetSize(unittest.TestCase):
    def test_fit_16_9(self):
        self.assertEqual(compute_target_size(1920, 1080, mode="fit"), (3840, 2160))

    def test_fit_keeps_aspect(self):
        w, h = compute_target_size(800, 600, mode="fit")
        self.assertEqual((w, h), (2880, 2160))

    def test_scale(self):
        self.assertEqual(compute_target_size(640, 360, mode="scale", scale=4), (2560, 1440))

    def test_stretch(self):
        self.assertEqual(compute_target_size(800, 600, mode="stretch"), (3840, 2160))


class TestUpscale(unittest.TestCase):
    def test_upscale_to_4k_fit(self):
        img = Image.new("RGB", (1920, 1080), (10, 20, 30))
        out = upscale_image(img)
        self.assertEqual(out.size, (3840, 2160))

    def test_upscale_small_image(self):
        img = Image.new("RGB", (640, 360), (10, 20, 30))
        out = upscale_image(img)
        self.assertEqual(out.size, (3840, 2160))

    def test_upscale_rgba_keeps_alpha(self):
        img = Image.new("RGBA", (320, 180), (10, 20, 30, 128))
        out = upscale_image(img)
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.size, (3840, 2160))

    def test_no_sharpen(self):
        img = Image.new("RGB", (640, 360), (10, 20, 30))
        out = upscale_image(img, sharpen=0)
        self.assertEqual(out.size, (3840, 2160))


if __name__ == "__main__":
    unittest.main()
