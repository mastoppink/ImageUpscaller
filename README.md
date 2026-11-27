# ImageUpscaller

Upscale gambar ke **4K (3840×2160)** dari terminal, dengan detail semaksimal mungkin.

> Jujur dulu: tidak ada upscaler yang bisa menciptakan detail yang memang tidak ada di foto aslinya. Yang dilakukan ImageUpscaller adalah **mempertahankan dan menonjolkan detail yang sudah ada** — bukan sulap. Hasilnya jauh lebih tajam daripada resize biasa, tapi tetap terbatas oleh kualitas sumbernya. Kalau sumbernya buram parah, hasilnya akan tetap buram, hanya lebih besar.

## Cara kerja

Engine default (`hq`, tanpa GPU / tanpa download model):

1. **Denoise ringan** (opsional, `--denoise`) — supaya noise tidak ikut diperbesar.
2. **Upscale bertahap** — kalau faktor skalanya besar, naik bertahap maksimal 2× per langkah dengan Lanczos, supaya tepi lebih bersih daripada sekali lompat besar.
3. **Detail recovery** — Unsharp Mask + penajaman, kontras, dan warna yang lembut setelah upscale.

Engine AI opsional (`--engine ai`, Real-ESRGAN + SwinIR) tersedia untuk tekstur
yang lebih halus, tapi butuh install PyTorch + model secara terpisah.
Fokusnya **landscape / foto**, bukan wajah — jadi tidak ada GFPGAN / face restoration.

## Instalasi

Butuh Python 3.9+.

```bash
git clone https://github.com/mastoppink/ImageUpscaller.git
cd ImageUpscaller
pip install -r requirements.txt
# atau:
pip install .
```

Setelah `pip install .`, perintahnya jadi `imageupscaller`. Tanpa install pun bisa:

```bash
python -m imageupscaller foto.jpg
```

## Penggunaan

### Satu gambar → 4K

```bash
# 1920x1080 -> 3840x2160, hasil: foto_4k.jpg di folder yang sama
python -m imageupscaller foto.jpg

# Tentukan file output sendiri
python -m imageupscaller foto.jpg -o hasil/foto-4k.png

# Foto lama / ber-noise
python -m imageupscaller foto.jpg --denoise --sharpen 1.2
```

### Mode ukuran

| Mode | Perilaku |
| --- | --- |
| `fit` (default) | Muat di dalam 3840×2160, jaga rasio aspek, tanpa crop. Foto 800×600 → 2880×2160. |
| `fill` | Penuhi 3840×2160 lalu crop tengah. Hasil selalu tepat 3840×2160. |
| `stretch` | Paksa tepat 3840×2160 (bisa merusak rasio aspek). |
| `scale` | Kalikan ukuran, mis. `--scale 4`. Target 4K diabaikan. |

```bash
python -m imageupscaller foto.jpg --mode fill
python -m imageupscaller foto.jpg --mode scale --scale 4
python -m imageupscaller foto.jpg --target 2560x1440
```

### Batch — satu folder sekaligus

```bash
python -m imageupscaller folder-foto/ -o hasil/ --recursive
```

File output diberi suffix `_4k` secara default, mis. `foto_4k.jpg`. File yang sudah ada dilewati, kecuali pakai `--overwrite`.

### Opsi lain

```bash
python -m imageupscaller foto.jpg --format png --quality 95
python -m imageupscaller foto.jpg --sharpen 0      # tanpa penajaman
python -m imageupscaller foto.jpg --sharpen 1.5    # penajaman lebih kuat
python -m imageupscaller --help
```

Format input yang didukung: JPG, PNG, WebP, BMP, TIFF.

## Engine AI (opsional, landscape)

```bash
# CPU (lambat, untuk tes) atau CUDA (disarankan, butuh GPU NVIDIA):
./scripts/install-ai.sh        # CPU
./scripts/install-ai.sh cuda   # CUDA
# atau manual:
pip install -r requirements-ai.txt
```

Model AI diunduh otomatis saat pertama dipakai, ke `~/.cache/imageupscaller/models/`.

```bash
python -m imageupscaller --list-ai-models

# Landscape umum — default AI
python -m imageupscaller foto.jpg --engine ai --ai-model realesrgan-x4plus

# Landscape real-world, model general yang lebih baru
python -m imageupscaller foto.jpg --engine ai --ai-model realesrgan-general-x4v3

# Landscape rusak / JPEG parah — SwinIR, seimbang
python -m imageupscaller foto.jpg --engine ai --ai-model swinir-m-real --tile 400

# SwinIR kualitas terbaik, paling berat
python -m imageupscaller foto.jpg --engine ai --ai-model swinir-l-real --tile 400 --ai-auto-install
```

| Model AI | Cocok untuk | Ukuran |
| --- | --- | --- |
| `realesrgan-x4plus` (default) | Landscape / foto umum | ~67 MB |
| `realesrgan-general-x4v3` | Foto real-world / landscape | ~5 MB |
| `swinir-m-real` | Landscape rusak / JPEG parah | ~67 MB |
| `swinir-l-real` | Landscape rusak, kualitas terbaik | ~143 MB |

Semua model AI fixed 4x, lalu hasilnya di-fit ke target 4K (`--target` / `--mode`
tetap berlaku). `--tile 400` berguna kalau VRAM / RAM tidak cukup untuk
memproses gambar utuh sekaligus.

Catatan SwinIR: SwinIR tidak ada paket pip-nya, jadi CLI memakai repo resminya
(`JingyunLiang/SwinIR`, `main_test_swinir.py --task real_sr`). Clone otomatis
dengan `--ai-auto-install`, atau manual ke `~/.cache/imageupscaller/swinir`.
Model classical SwinIR sengaja tidak disertakan — script resminya butuh
pasangan gambar GT/LQ, tidak cocok untuk satu file input.

**Hasil tes nyata (CPU, 27 Nov 2026):** Real-ESRGAN x4plus berhasil 240×135 →
960×540 dalam 29 detik; SwinIR M-real berhasil 240×135 → 960×540 dalam 86 detik.
Di CPU memang lambat — di GPU jauh lebih cepat. Tes ini juga menemukan dua
jebakan install yang sudah dicatat di `requirements-ai.txt` / `scripts/install-ai.sh`:
BasicSR 1.4.2 tidak cocok dengan torchvision ≥ 0.17 (import `functional_tensor`
yang sudah dihapus), jadi torch dipin ke 2.4.1 / torchvision 0.19.1; dan install
BasicSR dari source butuh `--no-build-isolation` kalau tidak, pip akan
mengunduh ulang torch CUDA ke build-env.

Kalau paket AI belum terpasang, CLI akan memberitahu cara install-nya, bukan diam-diam fallback ke engine biasa.

## Tes

```bash
python -m unittest discover -s tests -v
```

## Struktur

```
ImageUpscaller/
├── imageupscaller/
│   ├── __init__.py
│   ├── __main__.py      # python -m imageupscaller
│   ├── cli.py           # argumen CLI, batch, output
│   ├── upscale.py       # pipeline inti: denoise, Lanczos bertahap, detail
│   └── ai.py            # engine AI landscape: Real-ESRGAN + SwinIR (opsional)
├── scripts/
│   └── install-ai.sh    # install PyTorch + paket AI (CPU / CUDA)
├── tests/
│   └── test_upscale.py
│   └── test_ai.py       # registry model AI, fit ke target, pesan error
├── requirements.txt
├── requirements-ai.txt
├── pyproject.toml
└── README.md
```

## Lisensi

MIT — lihat `LICENSE`.
