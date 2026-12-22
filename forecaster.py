"""
Prakiraan cuaca jangka pendek (+-30 menit) 3 kelas: Cerah, Mendung, Hujan.
BUKAN model prediksi terlatih: ini sistem skor berbasis TREN dari sensor + kamera selama 30 menit terakhir.
Cara memvalidasinya ada di evaluate_forecast.py (bandingkan prakiraan dengan cuaca 30 menit kemudian).
"""
import time
from collections import deque


class Forecaster:
    def __init__(self, window_s=1800, min_span_s=600):
        self.window_s, self.min_span_s = window_s, min_span_s
        self.rows = deque()   # (ts, temp, hum, light, uv, rain, cloud)

    def add(self, temp, hum, light, uv, rain, cloud=None, ts=None):
        """cloud = peluang kamera (mendung + hujan), 0..1, atau None jika kamera putus."""
        ts = time.time() if ts is None else ts
        self.rows.append((ts, temp, hum, light, uv, rain, cloud))
        while self.rows and ts - self.rows[0][0] > self.window_s:
            self.rows.popleft()

    @staticmethod
    def _avg(rows, i):
        v = [r[i] for r in rows if r[i] is not None]
        return sum(v) / len(v) if v else None

    def predict(self, label):
        rows = list(self.rows)
        if len(rows) < 6 or rows[-1][0] - rows[0][0] < self.min_span_s:
            return {"ready": False, "cls": "", "short": "", "score": 0,
                    "text": "Prediksi: mengumpulkan data (butuh sekitar 10 menit)"}
        a, b = rows[:3], rows[-3:]
        avg = self._avg

        def delta(i):
            x, y = avg(a, i), avg(b, i)
            return None if x is None or y is None else y - x

        hum, dh, dt, dl, dc = avg(b, 2), delta(2), delta(1), delta(3), delta(6)
        cloud, uv0, uv1 = avg(b, 6), avg(a, 4), avg(b, 4)
        rain0, rain1 = avg(a, 5), avg(b, 5)
        light0, light1 = avg(a, 3), avg(b, 3)

        score, why = 0, []
        if hum is not None:
            if hum >= 92: score += 2; why.append("lembap sangat tinggi")
            elif hum >= 85: score += 1; why.append("lembap tinggi")
        if dh is not None:
            if dh >= 8: score += 2; why.append("lembap naik cepat")
            elif dh >= 4: score += 1; why.append("lembap naik")
        if dt is not None and dt <= -1.0:
            score += 1; why.append("suhu turun")
        if cloud is not None:
            if cloud >= 0.6: score += 1; why.append("langit berawan (kamera)")
            if dc is not None and dc >= 0.2: score += 1; why.append("awan bertambah")
        if dl is not None and light0 is not None and light0 > 30 and light1 > 30 and dl <= -15:
            score += 1; why.append("cahaya turun")
        if uv0 is not None and uv1 is not None and uv0 >= 1.0 and uv1 <= 0.6 * uv0:
            score += 1; why.append("UV turun")

        if label == "Hujan":
            if rain0 is not None and rain1 is not None and rain1 < rain0 - 20 and (dh is None or dh < 0):
                cls, why = "Mendung", ["hujan mereda"]
            else:
                cls, why = "Hujan", ["hujan berlanjut"]
        elif score >= 5:
            cls = "Hujan"
        elif score >= 3:
            cls = "Mendung"
        elif label == "Mendung" and dc is not None and dc <= -0.2 and (hum is None or hum < 85):
            cls, why = "Cerah", ["awan berkurang"]
        elif label in ("Cerah", "Mendung"):
            cls = label
            why = why or ["tidak ada tanda perubahan"]
        else:                                  # Malam / Tidak yakin
            cls = "Mendung" if (hum or 0) >= 85 else "Cerah"
        text = f"Prediksi +30 menit: {cls} (skor risiko hujan {score}/9: {', '.join(why) or 'stabil'})"
        return {"ready": True, "cls": cls, "short": f"Next:{cls}", "score": score, "text": text}
