# ImageUpscaller

Upscale gambar ke **4K (3840×2160)** dari terminal, dengan detail semaksimal mungkin.

> Jujur dulu: tidak ada upscaler yang bisa menciptakan detail yang memang tidak ada di foto aslinya. Yang dilakukan ImageUpscaller adalah **mempertahankan dan menonjolkan detail yang sudah ada** — bukan sulap. Hasilnya jauh lebih tajam daripada resize biasa, tapi tetap terbatas oleh kualitas sumbernya. Kalau sumbernya buram parah, hasilnya akan tetap buram, hanya lebih besar.

## Cara kerja

Engine default (`hq`, tanpa GPU / tanpa download model):

1. **Denoise ringan** (opsional, `--denoise`) — supaya noise tidak ikut diperbesar.
2. **Upscale bertahap** — kalau faktor skalanya besar, naik bertahap maksimal 2× per langkah dengan Lanczos, supaya tepi lebih bersih daripada sekali lompat besar.
3. **Detail recovery** — Unsharp Mask + penajaman, kontras, dan warna yang lembut setelah upscale.

Engine AI opsional (`--engine ai`, Real-ESRGAN) tersedia untuk tekstur yang lebih halus, tapi butuh install PyTorch + model secara terpisah.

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

## Engine AI (opsional)

```bash
pip install realesrgan basicsr facexlib gfpgan torch torchvision
python -m imageupscaller foto.jpg --engine ai --scale 4
```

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
│   └── ai.py            # engine Real-ESRGAN (opsional)
├── tests/
│   └── test_upscale.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Lisensi

MIT — lihat `LICENSE`.
