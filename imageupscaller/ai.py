"""Optional AI engine: Real-ESRGAN + SwinIR, focused on landscape / photos.

No face restoration here on purpose -- the user wants landscape, not
portraits. So there is no GFPGAN / CodeFormer in this module.

Models (all weights are downloaded on first use, into
``~/.cache/imageupscaller/models/`` -- set ``IMAGEUPSCALLER_MODEL_DIR``
to change that):

Real-ESRGAN (native Python, ``pip install realesrgan basicsr``):
- ``realesrgan-x4plus`` (default) -- general photos / landscape, 4x, 67 MB.
  RRDBNet, from xinntao/Real-ESRGAN v0.1.0.
- ``realesrgan-general-x4v3`` -- newer general model, 4x. SRVGGNetCompact,
  from xinntao/Real-ESRGAN v0.2.5.0. Often cleaner on real-world photos.

SwinIR (official repo, no PyPI package -- see ``ensure_swinir``):
- ``swinir-m-real`` -- real-world landscape restoration, 4x, medium.
  Good balance of quality / speed / VRAM.
- ``swinir-l-real`` -- same, large model. Best SwinIR quality, slower,
  needs more VRAM.

Both families upscale by a fixed 4x. The result is then fitted to the
requested target (default 4K 3840x2160, mode fit/fill/stretch) with the
same Lanczos step used by the ``hq`` engine, so ``--target`` / ``--mode``
keep working with ``--engine ai``.

Requirements: PyTorch + the model packages. GPU is strongly recommended;
CPU works but is 10-20x slower. Install with::

    pip install -r requirements-ai.txt

or, for CUDA, install torch from pytorch.org first, then the rest.
If the packages are not installed, the CLI reports that clearly instead
of silently falling back to the ``hq`` engine.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from PIL import Image

from .upscale import TARGET_4K, _parse_size, compute_target_size

__all__ = [
    "AI_MODELS",
    "AI_MISSING_MESSAGE",
    "ai_upscale_file",
    "download_model",
    "ensure_swinir",
    "list_ai_models",
]

AI_MISSING_MESSAGE = (
    "AI engine is not installed.\n"
    "Install it with:\n"
    "  pip install -r requirements-ai.txt\n"
    "  # or: pip install torch torchvision realesrgan basicsr opencv-python timm\n"
    "Then run again with --engine ai.\n"
    "Without it, use the default --engine hq, which needs only Pillow."
)

SWINIR_REPO = "https://github.com/JingyunLiang/SwinIR.git"

# name -> (family, url, filename, scale, description)
AI_MODELS: dict[str, dict] = {
    "realesrgan-x4plus": {
        "family": "realesrgan",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "filename": "RealESRGAN_x4plus.pth",
        "scale": 4,
        "size_mb": 67,
        "best_for": "Landscape / foto umum, 4x. Default AI.",
    },
    "realesrgan-general-x4v3": {
        "family": "realesrgan",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "filename": "realesr-general-x4v3.pth",
        "scale": 4,
        "size_mb": 5,
        "best_for": "Foto real-world / landscape, 4x. Model general yang lebih baru.",
    },
    "swinir-m-real": {
        "family": "swinir",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "filename": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "scale": 4,
        "size_mb": 67,
        "best_for": "Landscape rusak / JPEG parah, 4x. Seimbang kualitas vs kecepatan.",
    },
    "swinir-l-real": {
        "family": "swinir",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
        "filename": "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
        "scale": 4,
        "size_mb": 143,
        "best_for": "Landscape rusak, 4x. Kualitas SwinIR terbaik, paling lambat / berat.",
    },
}


def list_ai_models() -> str:
    lines = ["Model AI (landscape / foto):"]
    for name, info in AI_MODELS.items():
        lines.append(
            f"  {name:<28} {info['scale']}x  ~{info['size_mb']} MB  {info['best_for']}"
        )
    return "\n".join(lines)


def model_dir() -> Path:
    override = os.environ.get("IMAGEUPSCALLER_MODEL_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "imageupscaller" / "models"


def swinir_dir() -> Path:
    override = os.environ.get("IMAGEUPSCALLER_SWINIR_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "imageupscaller" / "swinir"


def download_model(name: str) -> Path:
    """Download a model weight on first use. Returns the local path."""
    if name not in AI_MODELS:
        raise ValueError(f"unknown AI model: {name!r}. Run --list-ai-models.")
    info = AI_MODELS[name]
    dest = model_dir() / info["filename"]
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh model {name} (~{info['size_mb']} MB) ...")
    tmp = dest.with_suffix(".tmp")
    urllib.request.urlretrieve(info["url"], tmp)
    if tmp.stat().st_size < 1_000_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download model {name} gagal / file terlalu kecil")
    tmp.replace(dest)
    return dest


def ensure_swinir(*, auto_install: bool = False) -> Path:
    """Locate the official SwinIR checkout, cloning it if asked to.

    SwinIR has no PyPI package, so the official repo is the install route:
    ``git clone https://github.com/JingyunLiang/SwinIR.git``.
    """
    candidates = [
        swinir_dir(),
        Path.cwd() / "SwinIR",
        Path(__file__).resolve().parent.parent / "SwinIR",
    ]
    for cand in candidates:
        if (cand / "main_test_swinir.py").exists():
            return cand
    if not auto_install:
        raise RuntimeError(
            "SwinIR belum terpasang.\n"
            "Pasang dengan salah satu cara ini:\n"
            "  git clone https://github.com/JingyunLiang/SwinIR.git "
            f"{swinir_dir()}\n"
            "  pip install torch torchvision opencv-python numpy timm\n"
            "Atau jalankan lagi dengan --ai-auto-install untuk clone otomatis."
        )
    if shutil.which("git") is None:
        raise RuntimeError("git tidak ditemukan, tidak bisa clone SwinIR otomatis.")
    dest = swinir_dir()
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Meng-clone SwinIR resmi ke {dest} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", SWINIR_REPO, str(dest)],
        check=True,
    )
    return dest


def _fit_to_target(
    img: Image.Image,
    *,
    target: tuple[int, int] = TARGET_4K,
    mode: str = "fit",
) -> Image.Image:
    """Fit an AI-upscaled image (usually src x 4) to the requested target."""
    if mode == "fill":
        # Cover target, then centre-crop.
        factor = max(target[0] / img.width, target[1] / img.height)
        w, h = max(1, round(img.width * factor)), max(1, round(img.height * factor))
        img = img.resize((w, h), Image.LANCZOS)
        left = max(0, (img.width - target[0]) // 2)
        top = max(0, (img.height - target[1]) // 2)
        return img.crop((left, top, left + target[0], top + target[1]))
    if mode == "stretch":
        return img.resize(target, Image.LANCZOS)
    # fit (default): scale inside target, keep aspect ratio.
    w, h = compute_target_size(img.width, img.height, target=target, mode="fit")
    if (w, h) == img.size:
        return img
    return img.resize((w, h), Image.LANCZOS)


def _save_output(img: Image.Image, dst: Path, *, quality: int = 95) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict = {}
    fmt = dst.suffix.lower()
    if fmt in (".jpg", ".jpeg"):
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        save_kwargs = {"quality": quality, "optimize": True}
    elif fmt == ".webp":
        save_kwargs = {"quality": quality, "method": 6}
    elif fmt == ".png":
        save_kwargs = {"optimize": True}
    img.save(dst, **save_kwargs)


def _realesrgan_upscale(
    src: Path, *, model_name: str, weight: Path, tile: int
) -> Image.Image:
    try:
        import numpy as np
        import torch
        from realesrgan import RealESRGANer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(AI_MISSING_MESSAGE) from exc

    if model_name == "realesrgan-general-x4v3":
        from realesrgan.archs.srvgg_arch import SRVGGNetCompact  # type: ignore

        model = SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16,
            upscale=4, act_type="prelu",
        )
    else:  # realesrgan-x4plus
        from basicsr.archs.rrdbnet_arch import RRDBNet  # type: ignore

        model = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    upsampler = RealESRGANer(
        scale=4,
        model_path=str(weight),
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=(device == "cuda"),
        device=device,
    )
    with Image.open(src) as img:
        alpha = None
        if img.mode in ("RGBA", "LA"):
            alpha = img.getchannel("A")
        rgb = img.convert("RGB")
        output, _ = upsampler.enhance(np.array(rgb), outscale=4)
        out = Image.fromarray(output)
        if alpha is not None:
            alpha_up = alpha.resize(out.size, Image.LANCZOS)
            out = out.convert("RGBA")
            out.putalpha(alpha_up)
        return out


def _swinir_upscale(
    src: Path, *, model_name: str, weight: Path, tile: int, auto_install: bool
) -> Image.Image:
    try:
        import torch  # noqa: F401  -- SwinIR needs torch even via subprocess
    except ImportError as exc:
        raise RuntimeError(AI_MISSING_MESSAGE) from exc
    repo = ensure_swinir(auto_install=auto_install)
    script = repo / "main_test_swinir.py"
    if not script.exists():
        raise RuntimeError(f"main_test_swinir.py tidak ditemukan di {repo}")

    # Official main_test_swinir.py works on a folder and writes results
    # under <repo>/results/swinir_real_sr_x4[_large]/ as
    # "<stem>_SwinIR.png" (verified against the official script).
    # Clear that folder first so a stale run cannot be picked up.
    save_dir = repo / "results" / (
        "swinir_real_sr_x4_large" if model_name == "swinir-l-real" else "swinir_real_sr_x4"
    )
    if save_dir.exists():
        shutil.rmtree(save_dir)
    with tempfile.TemporaryDirectory(prefix="imageupscaller-swinir-") as tmp:
        in_dir = Path(tmp) / "input"
        in_dir.mkdir()
        # Keep the original filename: main_test preserves its stem in results.
        shutil.copy(src, in_dir / src.name)
        cmd = [
            sys.executable, str(script),
            "--task", "real_sr",
            "--scale", "4",
            "--model_path", str(weight),
            "--folder_lq", str(in_dir),
            "--tile", str(tile or 400),
        ]
        if model_name == "swinir-l-real":
            cmd.append("--large_model")
        result = subprocess.run(
            cmd, cwd=str(repo), capture_output=True, text=True, timeout=3600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"SwinIR gagal (exit {result.returncode}):\n"
                f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
            )
        out_path = save_dir / f"{src.stem}_SwinIR.png"
        if not out_path.exists():
            raise RuntimeError(
                "SwinIR selesai tapi file hasil tidak ditemukan di "
                f"{out_path}. Output terakhir:\n{result.stdout[-1000:]}"
            )
        return Image.open(out_path).copy()


def _check_ai_deps(model: str) -> None:
    """Fail fast with the install message before downloading a model."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(AI_MISSING_MESSAGE) from exc
    if AI_MODELS[model]["family"] == "realesrgan":
        try:
            import realesrgan  # noqa: F401
            import basicsr  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(AI_MISSING_MESSAGE) from exc


def ai_upscale_file(
    src: Path,
    dst: Path,
    *,
    model: str = "realesrgan-x4plus",
    scale: int = 4,
    tile: int = 0,
    target: str | tuple[int, int] = TARGET_4K,
    mode: str = "fit",
    auto_install_swinir: bool = False,
    quality: int = 95,
) -> tuple[int, int, tuple[int, int]]:
    """Upscale one file with an AI model. Returns ``(sw, sh, (dw, dh))``.

    ``scale`` is accepted for CLI compatibility but AI models here are
    fixed 4x; the 4x result is then fitted to ``target`` / ``mode``.
    """
    if model not in AI_MODELS:
        raise ValueError(f"unknown AI model: {model!r}. Run --list-ai-models.")
    if scale != 4:
        print("Catatan: model AI di sini fixed 4x; --scale diabaikan, hasil 4x lalu di-fit ke target.")
    if isinstance(target, str):
        target = _parse_size(target)

    _check_ai_deps(model)
    weight = download_model(model)
    info = AI_MODELS[model]
    with Image.open(src) as img:
        src_size = (img.width, img.height)

    if info["family"] == "realesrgan":
        out = _realesrgan_upscale(src, model_name=model, weight=weight, tile=tile)
    else:
        out = _swinir_upscale(
            src, model_name=model, weight=weight, tile=tile,
            auto_install=auto_install_swinir,
        )

    out = _fit_to_target(out, target=target, mode=mode)
    _save_output(out, dst, quality=quality)
    return src_size[0], src_size[1], out.size
