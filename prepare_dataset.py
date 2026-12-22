"""
Siapkan dataset 3 kelas (cerah, mendung, hujan) dari Kaggle + foto kamera sendiri,
buang duplikat, seimbangkan jumlah, lalu bagi train/val/test (70/15/15).

Struktur input (folder bernama kelas boleh bersarang di mana saja di bawah raw/):
  raw/kaggle_multiclass/...   (Cloudy, Rain, Shine, Sunrise)       vijaygiitk/multiclass-weather-dataset
  raw/kaggle_weather11/...    (hanya folder 'rain' yang dipakai)    jehanbhathena/weather-dataset
  raw/own/cerah|mendung|hujan/...   foto dari kamera HP kamu (SANGAT disarankan)
"""
import hashlib, os, random, shutil
from pathlib import Path

random.seed(42)
RAW, OUT = Path("raw"), Path("data/split")
MAX_PER_CLASS = 800        # batas per kelas (foto sendiri selalu dipertahankan)
INCLUDE_SUNRISE = False    # True = foto 'sunrise' dimasukkan ke 'cerah' (default dibuang karena ambigu)
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MAP = {"cloudy": "mendung", "cloud": "mendung", "mendung": "mendung",
       "rain": "hujan", "rainy": "hujan", "hujan": "hujan",
       "shine": "cerah", "sunny": "cerah", "cerah": "cerah"}
if INCLUDE_SUNRISE:
    MAP["sunrise"] = "cerah"

own, kaggle, seen = {}, {}, set()
for root, _, files in os.walk(RAW):
    cls = MAP.get(Path(root).name.lower().strip())
    if not cls:
        continue
    is_own = "own" in [p.lower() for p in Path(root).parts]
    for f in files:
        p = Path(root) / f
        if p.suffix.lower() not in EXT:
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:                       # duplikat persis
            continue
        seen.add(h)
        (own if is_own else kaggle).setdefault(cls, []).append(p)

if OUT.exists():
    shutil.rmtree(OUT)
classes = sorted(set(own) | set(kaggle))
if len(classes) != 3:
    print(f"PERINGATAN: ditemukan {len(classes)} kelas {classes}, seharusnya 3 (cerah, mendung, hujan). Cek folder raw/.")

print(f"{'kelas':<10}{'sendiri':>8}{'kaggle':>8}{'train':>7}{'val':>6}{'test':>6}")
for cls in classes:
    mine = own.get(cls, [])
    others = kaggle.get(cls, [])
    random.shuffle(others)
    paths = mine + others[: max(0, MAX_PER_CLASS - len(mine))]
    random.shuffle(paths)
    n = len(paths)
    a, b = int(n * 0.70), int(n * 0.85)
    parts = {"train": paths[:a], "val": paths[a:b], "test": paths[b:]}
    for split, items in parts.items():
        d = OUT / split / cls
        d.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(items):
            shutil.copy(p, d / f"{i}_{p.name}")
    print(f"{cls:<10}{len(mine):>8}{len(others):>8}{len(parts['train']):>7}{len(parts['val']):>6}{len(parts['test']):>6}")
    if n < 150:
        print(f"  PERINGATAN: kelas {cls} hanya {n} gambar, tambah foto sendiri agar akurat.")
