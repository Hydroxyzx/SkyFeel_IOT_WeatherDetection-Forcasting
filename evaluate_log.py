"""
Verifikasi lapangan DETEKSI. Isi kolom 'truth' di log.csv dengan kondisi cuaca sebenarnya
(pakai nama yang sama: Cerah, Mendung, Hujan, Malam). Cukup isi sebagian baris.
Membandingkan: kamera saja (kolom cnn) vs gabungan kamera + sensor (kolom final).
"""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("log.csv")
df["truth"] = df["truth"].fillna("").astype(str).str.strip()
df = df[df["truth"] != ""]
if len(df) == 0:
    raise SystemExit("Kolom 'truth' di log.csv masih kosong. Isi dengan cuaca sebenarnya (Cerah/Mendung/Hujan/Malam), lalu jalankan lagi.")
print(f"Jumlah sampel berlabel: {len(df)}\n")

for col, nama in (("cnn", "KAMERA SAJA (AI)"), ("final", "GABUNGAN KAMERA + SENSOR")):
    print("=" * 60)
    print(nama, f"| akurasi = {(df[col] == df['truth']).mean():.3f}")
    print(classification_report(df["truth"], df[col], zero_division=0))
    labels = sorted(set(df["truth"]) | set(df[col]))
    print(pd.DataFrame(confusion_matrix(df["truth"], df[col], labels=labels), index=labels, columns=labels), "\n")
