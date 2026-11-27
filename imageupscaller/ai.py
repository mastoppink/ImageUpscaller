"""Optional AI engine (Real-ESRGAN).

Real-ESRGAN can reconstruct finer texture than classic upscaling, at the
cost of a large model download, PyTorch, and a GPU (or a very slow CPU).
It is intentionally *optional*: the default ``hq`` engine in
``upscale.py`` works everywhere with only Pillow.

Install it when you want it:

    pip install realesrgan basicsr facexlib gfpgan torch torchvision

Then run with ``--engine ai``. If the packages are not installed, the
CLI reports that clearly instead of silently falling back.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

__all__ = ["ai_upscale_file", "AI_MISSING_MESSAGE"]

AI_MISSING_MESSAGE = (
    "AI engine (Real-ESRGAN) is not installed.\n"
    "Install it with:\n"
    "  pip install realesrgan basicsr facexlib gfpgan torch torchvision\n"
    "Then run again with --engine ai.\n"
    "Without it, use the default --engine hq, which needs only Pillow."
)


def ai_upscale_file(src: Path, dst: Path, *, scale: int = 4) -> tuple[int, int, tuple[int, int]]:
    """Upscale one file with Real-ESRGAN. Raises RuntimeError if missing."""
    try:
        import numpy as np  # noqa: F401
        from realesrgan import RealESRGANer  # type: ignore
        from basicsr.archs.rrdbnet_arch import RRDBNet  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on user install
        raise RuntimeError(AI_MISSING_MESSAGE) from exc

    import torch

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
    upsampler = RealESRGANer(
        scale=scale,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=torch.cuda.is_available(),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    with Image.open(src) as img:
        src_size = (img.width, img.height)
        rgb = img.convert("RGB")
        output, _ = upsampler.enhance(np.array(rgb), outscale=scale)
        out = Image.fromarray(output)
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst)
        return src_size[0], src_size[1], out.size
