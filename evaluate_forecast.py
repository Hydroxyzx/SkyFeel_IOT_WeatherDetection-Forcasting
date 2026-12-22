"""
Validasi PREDIKSI: bandingkan prakiraan di log.csv dengan cuaca sebenarnya 30 menit kemudian.
Cuaca sebenarnya = kolom 'truth' (jika kamu isi), kalau kosong dipakai kolom 'final' (hasil deteksi).
Pembanding 'persistence' = menebak cuaca 30 menit lagi SAMA dengan sekarang. Prakiraan baru berguna
jika akurasinya lebih tinggi dari persistence.
"""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

HORIZON, TOL = pd.Timedelta(minutes=30), pd.Timedelta(minutes=5)
CLASSES = ["Cerah", "Mendung", "Hujan"]

df = pd.read_csv("log.csv")
df["time"] = pd.to_datetime(df["time"])
truth = df["truth"].fillna("").astype(str).str.strip()
df["actual"] = truth.where(truth != "", df["final"])
df = df.sort_values("time")

fc = df[df["forecast"].astype(str).isin(CLASSES)].copy()
fc["target"] = fc["time"] + HORIZON
fut = df[["time", "actual"]].rename(columns={"time": "t2", "actual": "actual_future"})
m = pd.merge_asof(fc.sort_values("target"), fut, left_on="target", right_on="t2",
                  tolerance=TOL, direction="nearest").dropna(subset=["actual_future"])
m = m[m["actual_future"].isin(CLASSES) & m["final"].isin(CLASSES)]

if len(m) < 20:
    raise SystemExit(f"Baru {len(m)} pasangan data. Biarkan alat berjalan lebih lama (minimal beberapa jam, idealnya beberapa hari).")

print(f"Jumlah prakiraan yang bisa dinilai: {len(m)}\n")
acc_f = (m["forecast"] == m["actual_future"]).mean()
acc_p = (m["final"] == m["actual_future"]).mean()
print(f"Akurasi PRAKIRAAN        : {acc_f:.3f}")
print(f"Akurasi PERSISTENCE      : {acc_p:.3f}  (menebak cuaca nanti = cuaca sekarang)")
print("=> prakiraan lebih baik dari persistence" if acc_f > acc_p else "=> prakiraan BELUM lebih baik dari persistence")
print("\n", classification_report(m["actual_future"], m["forecast"], labels=CLASSES, zero_division=0))
print(pd.DataFrame(confusion_matrix(m["actual_future"], m["forecast"], labels=CLASSES), index=CLASSES, columns=CLASSES))
print("\n(baris = cuaca sebenarnya 30 menit kemudian, kolom = prakiraan)")
