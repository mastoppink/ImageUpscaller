"""Command-line interface for ImageUpscaller.

Usage examples (see README.md for the full list):

    python -m imageupscaller foto.jpg
    python -m imageupscaller foto.jpg -o hasil/
    python -m imageupscaller foto.jpg --mode fill --sharpen 1.3
    python -m imageupscaller folder-foto/ -o hasil/ --recursive
    python -m imageupscaller foto.jpg --scale 4 --format png
    python -m imageupscaller foto.jpg --engine ai --ai-model realesrgan-x4plus
    python -m imageupscaller foto.jpg --engine ai --ai-model swinir-m-real --tile 400
    python -m imageupscaller --list-ai-models
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .upscale import SUPPORTED_EXTENSIONS, TARGET_4K, _parse_size, upscale_file

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="imageupscaller",
        description="Upscale gambar ke 4K (3840x2160) dengan detail semaksimal mungkin.",
    )
    p.add_argument("input", nargs="?", default=None,
                   help="File gambar, atau folder berisi gambar (batch). "
                        "Tidak perlu diisi untuk --list-ai-models.")
    p.add_argument(
        "-o", "--output",
        default=None,
        help="File / folder output. Default: <nama>_4k.<ext> di folder yang sama, "
             "atau folder output/ untuk batch.",
    )
    p.add_argument(
        "--target", default="3840x2160",
        help="Ukuran target, mis. 3840x2160 (default). Diabaikan oleh --mode scale.",
    )
    p.add_argument(
        "--mode", choices=["fit", "fill", "stretch", "scale"], default="fit",
        help="fit: muat di dalam target tanpa crop/distorsi (default). "
             "fill: penuhi target lalu crop tengah. "
             "stretch: paksa tepat target (bisa distorsi). "
             "scale: kalikan ukuran dengan --scale.",
    )
    p.add_argument(
        "--scale", type=float, default=None,
        help="Faktor skala untuk --mode scale, mis. 2 atau 4.",
    )
    p.add_argument(
        "--engine", choices=["hq", "ai"], default="hq",
        help="hq: Lanczos bertahap + detail enhance, tanpa model (default). "
             "ai: Real-ESRGAN / SwinIR untuk landscape, butuh install terpisah (lihat README).",
    )
    p.add_argument(
        "--ai-model",
        choices=["realesrgan-x4plus", "realesrgan-general-x4v3", "swinir-m-real", "swinir-l-real"],
        default="realesrgan-x4plus",
        help="Model AI untuk --engine ai (default realesrgan-x4plus, landscape). "
             "Lihat --list-ai-models.",
    )
    p.add_argument(
        "--tile", type=int, default=0,
        help="Ukuran tile AI untuk hemat VRAM/RAM, mis. 400. 0 = tanpa tile (default, "
             "paling cepat kalau muat di memori).",
    )
    p.add_argument(
        "--ai-auto-install", action="store_true",
        help="Untuk model SwinIR: clone repo resmi SwinIR otomatis kalau belum ada.",
    )
    p.add_argument(
        "--list-ai-models", action="store_true",
        help="Tampilkan daftar model AI landscape dan keluar.",
    )
    p.add_argument(
        "--sharpen", type=float, default=1.0,
        help="Kekuatan penajaman detail 0..2 (default 1.0, 0 = mati).",
    )
    p.add_argument(
        "--denoise", action="store_true",
        help="Denoise ringan sebelum upscale (bagus untuk foto lama / JPEG ber-noise).",
    )
    p.add_argument(
        "--format", choices=["keep", "png", "jpg", "webp"], default="keep",
        help="Format output (default: sama seperti input).",
    )
    p.add_argument(
        "--quality", type=int, default=95,
        help="Kualitas JPG/WebP 1..100 (default 95).",
    )
    p.add_argument(
        "--suffix", default="_4k",
        help="Suffix nama file output untuk mode file tunggal / batch (default _4k).",
    )
    p.add_argument(
        "--recursive", action="store_true",
        help="Untuk input folder: proses juga subfolder.",
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Timpa file output kalau sudah ada. Tanpa ini, file yang ada dilewati.",
    )
    p.add_argument(
        "--quiet", action="store_true",
        help="Hanya tampilkan ringkasan, tanpa log per file.",
    )
    return p


def _output_path(src: Path, output: Path | None, *, is_batch: bool, fmt: str, suffix: str) -> Path:
    ext = src.suffix.lower()
    if fmt != "keep":
        ext = "." + ("jpg" if fmt == "jpg" else fmt)
    if is_batch:
        out_dir = output or Path("output")
        return out_dir / f"{src.stem}{suffix}{ext}"
    if output is None:
        return src.with_name(f"{src.stem}{suffix}{ext}")
    if output.suffix.lower() in SUPPORTED_EXTENSIONS or output.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        return output
    return output / f"{src.stem}{suffix}{ext}"


def _collect_inputs(inp: Path, recursive: bool) -> list[Path]:
    if inp.is_file():
        return [inp]
    pattern = "**/*" if recursive else "*"
    files = [f for f in inp.glob(pattern) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_ai_models:
        from .ai import list_ai_models

        print(list_ai_models())
        return 0

    if not args.input:
        print("error: input diperlukan, mis. python -m imageupscaller foto.jpg", file=sys.stderr)
        return 2

    if not (0 <= args.sharpen <= 2):
        print("error: --sharpen harus 0..2", file=sys.stderr)
        return 2
    if not (1 <= args.quality <= 100):
        print("error: --quality harus 1..100", file=sys.stderr)
        return 2
    if args.mode == "scale" and not args.scale:
        print("error: --mode scale butuh --scale, mis. --scale 4", file=sys.stderr)
        return 2
    try:
        target = _parse_size(args.target)
    except ValueError:
        print("error: --target tidak valid, pakai format 3840x2160", file=sys.stderr)
        return 2

    inp = Path(args.input)
    if not inp.exists():
        print(f"error: tidak ditemukan: {inp}", file=sys.stderr)
        return 2
    if inp.is_file() and inp.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"error: format tidak didukung: {inp.suffix} (didukung: {', '.join(sorted(SUPPORTED_EXTENSIONS))})", file=sys.stderr)
        return 2

    is_batch = inp.is_dir()
    files = _collect_inputs(inp, args.recursive)
    if not files:
        print(f"error: tidak ada gambar yang didukung di: {inp}", file=sys.stderr)
        return 2

    output = Path(args.output) if args.output else None
    if is_batch and output and output.suffix.lower() in SUPPORTED_EXTENSIONS:
        print("error: untuk input folder, --output harus berupa folder, bukan file", file=sys.stderr)
        return 2

    start = time.time()
    done = skipped = failed = 0
    for src in files:
        dst = _output_path(src, output, is_batch=is_batch, fmt=args.format, suffix=args.suffix)
        if dst.exists() and not args.overwrite:
            if not args.quiet:
                print(f"lewati (sudah ada): {dst}")
            skipped += 1
            continue
        try:
            if args.engine == "ai":
                from .ai import ai_upscale_file

                sw, sh, (dw, dh) = ai_upscale_file(
                    src, dst,
                    model=args.ai_model,
                    scale=int(args.scale or 4),
                    tile=args.tile,
                    target=target,
                    mode=args.mode,
                    auto_install_swinir=args.ai_auto_install,
                    quality=args.quality,
                )
            else:
                sw, sh, (dw, dh) = upscale_file(
                    src, dst,
                    target=target, mode=args.mode, scale=args.scale,
                    denoise=args.denoise, sharpen=args.sharpen,
                    quality=args.quality,
                )
            done += 1
            if not args.quiet:
                print(f"OK  {src}  {sw}x{sh} -> {dst}  {dw}x{dh}")
        except Exception as exc:  # noqa: BLE001 - report per file, keep batch going
            failed += 1
            print(f"GAGAL  {src}: {exc}", file=sys.stderr)

    elapsed = time.time() - start
    print(f"\nSelesai: {done} berhasil, {skipped} dilewati, {failed} gagal, {elapsed:.1f} detik.")
    if failed:
        print("Catatan: file yang gagal tidak menghentikan file lain. Cek pesan GAGAL di atas.")
    return 1 if failed and done == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
