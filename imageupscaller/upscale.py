"""Core upscaling pipeline for ImageUpscaller.

High-quality classic upscaling, no GPU / no model download needed:

1. Optional gentle denoise before upscaling, so noise is not amplified.
2. Progressive upscaling in steps of at most 2x (Lanczos), which keeps
   edges cleaner than one giant jump when the scale factor is large.
3. Detail recovery after upscaling: unsharp mask + mild contrast /
   colour / sharpness enhancement. This does not invent detail that was
   never in the source -- no upscaler can -- but it preserves and
   emphasises the detail that is there, instead of leaving a soft blur.

An optional AI engine (Real-ESRGAN) is supported through
``imageupscaller.ai`` when the user installs it separately. The default
engine is ``hq`` and works everywhere with only Pillow.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

__all__ = [
    "TARGET_4K",
    "SUPPORTED_EXTENSIONS",
    "compute_target_size",
    "upscale_image",
    "upscale_file",
]

TARGET_4K = (3840, 2160)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def _parse_size(text: str) -> tuple[int, int]:
    """Parse ``3840x2160`` (also accepts ``3840,2160``)."""
    text = text.lower().replace(",", "x").strip()
    width, height = text.split("x")
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError("target size must be positive")
    return w, h


def compute_target_size(
    src_w: int,
    src_h: int,
    *,
    target: tuple[int, int] = TARGET_4K,
    mode: str = "fit",
    scale: float | None = None,
) -> tuple[int, int]:
    """Return the output size for an input of ``src_w`` x ``src_h``.

    Modes:
    - ``fit``: scale to fit *inside* target, keep aspect ratio, no crop.
    - ``fill``: scale to cover target, then centre-crop to target.
    - ``stretch``: force exactly target (may distort aspect ratio).
    - ``scale``: multiply both sides by ``scale`` (target is ignored).
    """
    if mode == "scale":
        if scale is None or scale <= 0:
            raise ValueError("--scale is required with --mode scale")
        return max(1, round(src_w * scale)), max(1, round(src_h * scale))

    tw, th = target
    if mode == "stretch":
        return tw, th
    if mode == "fit":
        factor = min(tw / src_w, th / src_h)
        return max(1, round(src_w * factor)), max(1, round(src_h * factor))
    if mode == "fill":
        # Cover the target, then crop in upscale_image().
        factor = max(tw / src_w, th / src_h)
        return max(1, round(src_w * factor)), max(1, round(src_h * factor))
    raise ValueError(f"unknown mode: {mode!r} (fit / fill / stretch / scale)")


def _upscale_step(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """One Lanczos resize step."""
    return img.resize(size, Image.LANCZOS)


def _progressive_upscale(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Upscale in <=2x steps to reduce ringing / softness on big jumps."""
    cur_w, cur_h = img.size
    dst_w, dst_h = size
    if dst_w <= cur_w and dst_h <= cur_h:
        return _upscale_step(img, size)

    factor = max(dst_w / cur_w, dst_h / cur_h)
    steps = max(1, math.ceil(math.log2(factor))) if factor > 1 else 1
    current = img
    for i in range(1, steps + 1):
        t = i / steps
        # Geometric progression so each step is roughly equal.
        step_factor = factor ** t
        w = max(1, round(cur_w * step_factor))
        h = max(1, round(cur_h * step_factor))
        if i == steps:
            w, h = dst_w, dst_h
        current = _upscale_step(current, (w, h))
    return current


def _enhance_detail(
    img: Image.Image,
    *,
    sharpen: float = 1.0,
    contrast: float = 1.05,
    color: float = 1.02,
) -> Image.Image:
    """Recover / emphasise detail after upscaling.

    ``sharpen`` is a 0..2 multiplier for the unsharp-mask strength.
    0 disables sharpening, 1 is the default, 2 is very strong.
    """
    if sharpen > 0:
        percent = int(120 * sharpen)
        img = img.filter(
            ImageFilter.UnsharpMask(radius=2, percent=percent, threshold=2)
        )
        img = ImageEnhance.Sharpness(img).enhance(1.0 + 0.15 * sharpen)
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if color != 1.0:
        img = ImageEnhance.Color(img).enhance(color)
    return img


def upscale_image(
    img: Image.Image,
    *,
    target: tuple[int, int] = TARGET_4K,
    mode: str = "fit",
    scale: float | None = None,
    denoise: bool = False,
    sharpen: float = 1.0,
    contrast: float = 1.05,
    color: float = 1.02,
) -> Image.Image:
    """Upscale a Pillow image to 4K (or the requested target / scale)."""
    img = ImageOps.exif_transpose(img)

    # Keep transparency: upscale RGB and alpha separately, then rejoin.
    alpha = None
    if img.mode in ("RGBA", "LA"):
        alpha = img.getchannel("A")
        img = img.convert("RGB")
    elif img.mode == "P":
        img = img.convert("RGBA") if "transparency" in img.info else img.convert("RGB")
        if img.mode == "RGBA":
            alpha = img.getchannel("A")
            img = img.convert("RGB")
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    if denoise:
        img = img.filter(ImageFilter.MedianFilter(size=3))

    out_w, out_h = compute_target_size(img.width, img.height, target=target, mode=mode, scale=scale)

    if mode == "fill":
        upscaled = _progressive_upscale(img, (out_w, out_h))
        # Centre-crop to the exact target.
        left = max(0, (upscaled.width - target[0]) // 2)
        top = max(0, (upscaled.height - target[1]) // 2)
        upscaled = upscaled.crop((left, top, left + target[0], top + target[1]))
    else:
        upscaled = _progressive_upscale(img, (out_w, out_h))

    upscaled = _enhance_detail(upscaled, sharpen=sharpen, contrast=contrast, color=color)

    if alpha is not None:
        alpha_up = _progressive_upscale(alpha, upscaled.size)
        upscaled = upscaled.convert("RGBA")
        upscaled.putalpha(alpha_up)

    return upscaled


def upscale_file(
    src: Path,
    dst: Path,
    *,
    target: tuple[int, int] = TARGET_4K,
    mode: str = "fit",
    scale: float | None = None,
    denoise: bool = False,
    sharpen: float = 1.0,
    contrast: float = 1.05,
    color: float = 1.02,
    quality: int = 95,
) -> tuple[int, int, tuple[int, int]]:
    """Upscale one file. Returns ``(src_w, src_h, (dst_w, dst_h))``."""
    with Image.open(src) as img:
        src_size = (img.width, img.height)
        out = upscale_image(
            img,
            target=target,
            mode=mode,
            scale=scale,
            denoise=denoise,
            sharpen=sharpen,
            contrast=contrast,
            color=color,
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs: dict = {}
        fmt = dst.suffix.lower()
        if fmt in (".jpg", ".jpeg"):
            if out.mode in ("RGBA", "LA", "P"):
                out = out.convert("RGB")
            save_kwargs = {"quality": quality, "optimize": True}
        elif fmt == ".webp":
            save_kwargs = {"quality": quality, "method": 6}
        elif fmt == ".png":
            save_kwargs = {"optimize": True}
        out.save(dst, **save_kwargs)
        return src_size[0], src_size[1], out.size
