"""
Server LIVE deteksi + prediksi cuaca 3 kelas (cerah, mendung, hujan): kamera HP + sensor ESP32.
Kamera putus -> otomatis pakai sensor saja. Sensor putus -> kamera saja. Pulih sendiri saat tersambung lagi.

Jalankan:  python live_server.py [SUMBER_KAMERA]
  SUMBER_KAMERA (atau env CAMERA_SOURCE):
    0 / 1 / 2          webcam (termasuk DroidCam Client / Iriun di Windows; 0 = webcam laptop untuk tes)
    http://IP:PORT/..  stream MJPEG;  alamat berakhiran .jpg = snapshot (mis. IP Webcam Android /shot.jpg)
    latest.jpg         file foto (mode manual)
Dashboard: http://localhost:5000      ESP32 POST ke http://IP_LAPTOP:5000/predict
"""
import csv, json, os, sys, threading, time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import requests
import tensorflow as tf
from flask import Flask, Response, jsonify, request

from forecaster import Forecaster

SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAMERA_SOURCE", "0")
INFER_INTERVAL = 1.0      # detik antar deteksi
CAMERA_TIMEOUT = 5.0      # frame lebih tua dari ini = kamera dianggap putus
SENSOR_TIMEOUT = 30.0     # data ESP32 lebih tua dari ini = sensor dianggap putus
RECONNECT_S = 3.0
SMOOTH_N = 5              # rata-rata N deteksi terakhir agar label tidak berkedip
MIN_CONF = 0.55           # keyakinan kamera minimum
HUJAN_CAM_MIN = 0.70      # kamera bilang hujan tapi sensor hujan kering: butuh keyakinan setinggi ini
RAIN_WET = 40             # persen basah sensor hujan = dianggap hujan
DARK = 8                  # persen cahaya di bawah ini = malam (kamera tidak andal)
NIGHT_LABEL = True        # True: tampilkan 'Malam' saat gelap; False: tebak dari sensor
UV_CERAH, UV_MENDUNG = 4.0, 1.5   # ambang awal UV index siang hari; sesuaikan setelah melihat data log
LOG_FILE = "log.csv"

model = tf.keras.models.load_model("weather_model.keras")
CLASSES = json.load(open("class_names.json"))
LABEL = {"cerah": "Cerah", "mendung": "Mendung", "hujan": "Hujan"}
name_of = lambda c: LABEL.get(c, str(c).capitalize())


# ---------------------------------------------------------------- kamera (thread)
class Camera(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, s = source, source.lower()
        if source.isdigit():
            self.kind = "index"
        elif s.startswith("http"):
            self.kind = "snapshot" if s.split("?")[0].endswith((".jpg", ".jpeg")) else "stream"
        else:
            self.kind = "file"
        self.frame, self.ts, self.lock = None, 0.0, threading.Lock()

    def _set(self, frame):
        with self.lock:
            self.frame, self.ts = frame, time.time()

    def get(self):
        """Frame terbaru, atau None jika kamera putus / frame terlalu tua."""
        with self.lock:
            if self.frame is None or time.time() - self.ts > CAMERA_TIMEOUT:
                return None
            return self.frame.copy()

    def run(self):
        while True:
            try:
                {"index": self._capture, "stream": self._capture,
                 "snapshot": self._snapshot, "file": self._file}[self.kind]()
            except Exception as e:
                print(f"[kamera] {type(e).__name__}: {e} -> coba lagi {RECONNECT_S:.0f} dtk")
            time.sleep(RECONNECT_S)

    def _capture(self):
        if self.kind == "index":
            idx = int(self.source)
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError("tidak bisa membuka sumber kamera")
        print("[kamera] terhubung:", self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        fails = 0
        while fails < 30:
            ok, frame = cap.read()
            if ok:
                fails = 0
                self._set(frame)
            else:
                fails += 1
                time.sleep(0.1)
        cap.release()
        raise RuntimeError("stream terputus")

    def _snapshot(self):
        while True:
            r = requests.get(self.source, timeout=3)
            frame = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError("balasan bukan gambar")
            self._set(frame)
            time.sleep(0.3)

    def _file(self):
        while True:
            frame = cv2.imread(self.source)
            if frame is None:
                raise RuntimeError(f"file {self.source} tidak ditemukan")
            self._set(frame)
            time.sleep(1)


cam = Camera(SOURCE)

# ---------------------------------------------------------------- deteksi AI (thread)
pred = None      # {"cls","conf","probs","ts","fts"} deteksi terakhir (sudah dihaluskan)
sensors = None   # data terakhir dari ESP32
forecaster = Forecaster()
EMPTY_FC = {"ready": False, "cls": "", "short": "", "score": 0, "text": "Prediksi: menunggu data sensor"}


def infer_loop():
    global pred
    window = deque(maxlen=SMOOTH_N)
    while True:
        frame = cam.get()
        if frame is None:
            window.clear()
            time.sleep(0.5)
            continue
        fts = cam.ts          # waktu frame ini diambil (untuk mendeteksi kamera putus tepat waktu)
        rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224))
        probs = model(np.expand_dims(rgb.astype("float32"), 0), training=False).numpy()[0]
        window.append(probs)
        avg = np.mean(window, axis=0)
        i = int(np.argmax(avg))
        pred = {"cls": CLASSES[i], "conf": float(avg[i]), "probs": avg.tolist(), "ts": time.time(), "fts": fts}
        time.sleep(INFER_INTERVAL)


def cloudiness():
    """Peluang kamera untuk mendung + hujan (0..1), atau None jika kamera tidak aktif."""
    p = pred
    if p is None or time.time() - p["fts"] >= CAMERA_TIMEOUT:
        return None
    return float(sum(pr for c, pr in zip(CLASSES, p["probs"]) if c in ("mendung", "hujan")))


# ---------------------------------------------------------------- fusion
def sensor_guess(hum, light, uv):
    """Tebakan dari sensor saja (3 kelas). Hujan hanya dari sensor hujan, bukan dari sini."""
    if hum >= 90:
        return "Mendung"
    bright = light >= 60
    if bright and uv is not None:
        if uv >= UV_CERAH and hum < 85:
            return "Cerah"
        if uv < UV_MENDUNG:
            return "Mendung"
    if bright and hum < 75:
        return "Cerah"
    if light < 40:
        return "Mendung"
    return "Mendung" if hum >= 80 else "Cerah"


def fuse(cls, conf, hum, light, rain, uv):
    if rain >= RAIN_WET:                              # sensor hujan basah = bukti paling kuat
        return "Hujan"
    if light < DARK:                                  # gelap -> kamera tidak andal
        return "Malam" if NIGHT_LABEL else sensor_guess(hum, light, uv)
    if cls is None or conf < MIN_CONF:                # kamera putus / ragu -> sensor
        return sensor_guess(hum, light, uv)
    if cls == "hujan" and conf < HUJAN_CAM_MIN:       # kamera ragu soal hujan, sensor kering
        return "Mendung"
    return name_of(cls)


def current_result():
    now = time.time()
    p, s = pred, sensors
    cam_ok = p is not None and now - p["fts"] < CAMERA_TIMEOUT   # umur frame, bukan umur deteksi
    sen_ok = s is not None and now - s["ts"] < SENSOR_TIMEOUT
    cls, conf = (p["cls"], p["conf"]) if cam_ok else (None, 0.0)
    if cam_ok and sen_ok:
        mode, label = "KAMERA + SENSOR", fuse(cls, conf, s["hum"], s["light"], s["rain"], s["uv"])
    elif sen_ok:
        mode, label = "SENSOR SAJA (kamera tidak terhubung)", fuse(None, 0, s["hum"], s["light"], s["rain"], s["uv"])
    elif cam_ok:
        mode, label = "KAMERA SAJA (sensor tidak terhubung)", (name_of(cls) if conf >= MIN_CONF else "Tidak yakin")
    else:
        mode, label = "MENUNGGU DATA", "-"
    top3 = []
    if cam_ok:
        order = np.argsort(p["probs"])[::-1]
        top3 = [[name_of(CLASSES[i]), round(p["probs"][i] * 100, 1)] for i in order]
    sens = {k: s[k] for k in ("temp", "hum", "light", "rain", "uv")} if sen_ok else None
    return {"label": label, "mode": mode, "camera_ok": cam_ok, "sensor_ok": sen_ok, "cnn": cls, "conf": conf,
            "top3": top3, "sensors": sens, "forecast": s["fc"] if sen_ok else EMPTY_FC}


# ---------------------------------------------------------------- web server
app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():
    """Dipanggil ESP32 (JSON: temp, hum, light, rain, uv). Tidak menunggu kamera -> balasan cepat."""
    global sensors
    d = request.get_json(force=True)
    s = {k: float(d[k]) for k in ("temp", "hum", "light", "rain")}
    s["uv"] = float(d["uv"]) if d.get("uv") is not None else None
    s["ts"], s["fc"] = time.time(), EMPTY_FC
    sensors = s
    r = current_result()
    forecaster.add(s["temp"], s["hum"], s["light"], s["uv"], s["rain"], cloudiness(), s["ts"])
    fc = forecaster.predict(r["label"])
    s["fc"] = r["forecast"] = fc
    cnn = name_of(r["cnn"]) if r["camera_ok"] else "-"
    try:
        new = not os.path.exists(LOG_FILE)
        with open(LOG_FILE, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "temp", "hum", "light", "rain", "uv", "cnn", "conf", "final", "forecast", "truth"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), s["temp"], s["hum"], s["light"], s["rain"],
                        "" if s["uv"] is None else s["uv"], cnn, round(r["conf"], 3), r["label"],
                        fc["cls"] if fc["ready"] else "", ""])
    except PermissionError:
        print("[log] log.csv terbuka di program lain (Excel?) -> baris ini tidak dicatat")
    print(f"T={s['temp']:.1f} H={s['hum']:.0f} L={s['light']:.0f} R={s['rain']:.0f} UV={s['uv']} | {r['mode']} | "
          f"CNN={r['cnn']}({r['conf']:.2f}) -> {r['label']} | {fc['short'] or 'prediksi: menunggu data'}")
    return jsonify({"label": r["label"][:16], "forecast": fc["short"] if fc["ready"] else ""})


@app.route("/state")
def state():
    return jsonify(current_result())


def overlay_frame():
    frame = cam.get()
    if frame is None:
        img = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(img, "Kamera tidak terhubung", (110, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        img = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
    r = current_result()
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
    txt = f"{r['label']} {r['conf'] * 100:.0f}%" if r["camera_ok"] else r["label"]
    cv2.putText(img, f"{txt} | {r['mode'].split(' (')[0]}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            ok, buf = cv2.imencode(".jpg", overlay_frame(), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            time.sleep(0.15)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


HTML = """<!doctype html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SkyFeel | Deteksi & Prediksi Cuaca</title>
<link href="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap" rel="stylesheet">
<style>
:root{--navy:#161a3d;--sky:#8fd3ff;--cream:#fff3dc;--green:#c8f0b0;--blue:#bfe6ff;--yel:#ffdf66;--sal:#ffc9b3;--lil:#e3d4ff;--red:#c0301f;--ok:#2f9e44}
*{box-sizing:border-box}
body{margin:0;background:var(--cream);color:var(--navy);font-family:'VT323','Courier New',monospace;font-size:21px;line-height:1.2}
.px{font-family:'Press Start 2P','Courier New',monospace;font-weight:700}
.hero{background:var(--sky);border-bottom:8px solid var(--navy);text-align:center;padding:18px 16px 14px;position:relative;overflow:hidden}
.hero .tag{display:inline-block;background:var(--navy);color:var(--yel);padding:8px 16px;font-size:14px;letter-spacing:2px}
.hero h1{margin:10px 0 6px;font-size:clamp(34px,7vw,78px);color:var(--navy);text-shadow:5px 5px 0 #fff}
.hero .sub{font-size:clamp(16px,2.2vw,24px);letter-spacing:3px}
.hero .sun{position:absolute;left:3%;top:22px}.hero .cloud{position:absolute;right:3%;top:30px}
@media(max-width:760px){.hero .sun,.hero .cloud{display:none}}
.wrap{max-width:1500px;margin:0 auto;padding:22px 18px 30px}
.card{background:#fff;border:4px solid var(--navy);box-shadow:6px 6px 0 var(--navy);padding:14px}
.dark{background:var(--navy);color:#fff}.dark h3{color:var(--yel)}
h3{margin:0 0 10px;font-size:13px;line-height:1.5}
.sec{font-size:18px;margin:26px 0 12px}
.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(300px,1fr);gap:22px;align-items:start}
@media(max-width:980px){.grid{grid-template-columns:1fr}}
.camhead{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:10px}
.camhead h3{margin:0}
#cam{display:block;width:100%;height:auto;min-height:380px;object-fit:contain;background:#000;border:4px solid var(--navy)}
:fullscreen{background:var(--cream);padding:14px;overflow:auto}:fullscreen #cam{height:calc(100vh - 90px);object-fit:contain}
button{font:inherit;font-size:18px;background:var(--yel);color:var(--navy);border:4px solid var(--navy);box-shadow:3px 3px 0 var(--navy);padding:2px 12px;cursor:pointer}
button:active{transform:translate(3px,3px);box-shadow:none}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.chip{border:3px solid var(--navy);padding:0 7px;font-size:17px;background:#fff;color:var(--navy)}
.chip.on{background:#b9f0c2}.chip.off{background:#ffb3a8}
.side{display:grid;gap:22px}
#nowcard{text-align:center;transition:background .4s}
#nowcard .lbl{font-size:20px}
#icon{margin:6px 0;min-height:72px}
#label{font-size:clamp(22px,3vw,34px);margin:4px 0}
#mode{font-size:19px;margin-top:6px}
#fcls{font-size:26px;color:var(--sky);margin:4px 0 8px}
#fcsub{font-size:19px;opacity:.95}
#warn{margin-top:10px;display:none;background:var(--yel);color:var(--navy);border:4px solid #fff;padding:6px 10px;text-align:center;animation:bl 1s steps(2) infinite}
@keyframes bl{50%{background:#fff}}
.sensors{display:grid;grid-template-columns:repeat(5,1fr);gap:16px}
@media(max-width:1100px){.sensors{grid-template-columns:repeat(2,1fr)}}
.sc .n{font-size:20px}.sc .v{font-size:clamp(16px,1.8vw,24px);margin:8px 0}.sc .t{font-size:18px;margin-left:6px}
.pbar{height:16px;border:3px solid var(--navy);background:#fff;margin-top:6px}
.pbar i{display:block;height:100%;width:0;background:var(--navy);transition:width .4s steps(8)}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
@media(max-width:1000px){.steps{grid-template-columns:repeat(2,1fr)}}
.steps .num{font-size:26px}.steps .stt{font-size:14px;margin:8px 0}.steps p{margin:0;font-size:20px}
.two{margin-top:26px}.fusi ul{columns:2;column-gap:36px}
@media(max-width:900px){.fusi ul{columns:1}}.fusi li{break-inside:avoid}
.ai .row{margin-bottom:10px;font-size:21px}.ai .row .pbar{margin-top:4px}
.ai .row.top .pbar i{background:var(--green);outline:0}.ai .row.top{font-weight:700}
.fusi ul{list-style:none;margin:0;padding:0}.fusi li{margin-bottom:10px;font-size:20px}
.fusi li b{display:block;color:var(--sky);font-weight:400}.fusi li b:before{content:"> "}
.off-banner{display:none;background:var(--red);color:#fff;text-align:center;padding:8px;border-bottom:4px solid var(--navy)}
.modal{display:none;position:fixed;inset:0;background:rgba(22,26,61,.72);align-items:center;justify-content:center;z-index:20;padding:16px}
.modal.open{display:flex}.modal .fusi{max-width:720px;width:100%}.modal .fusi ul{columns:1}
.hero .sun svg,.hero .cloud svg{height:clamp(40px,7vh,72px);width:auto}
footer{background:#3d9b47;border-top:8px solid var(--navy);text-align:center;padding:18px 10px;font-size:14px}
footer small{display:block;margin-top:8px;font-family:'VT323',monospace;font-size:19px;font-weight:400}
@media(min-width:981px) and (min-height:640px){
 html,body{height:100%;overflow:hidden}
 body{display:flex;flex-direction:column}
 .hero{padding:8px 16px 6px;border-bottom-width:6px;flex:none}
 .hero .tag{padding:3px 10px;font-size:10px}
 .hero h1{margin:4px 0 2px;font-size:clamp(26px,4.6vh,46px);text-shadow:3px 3px 0 #fff}
 .hero .sun,.hero .cloud{top:50%;transform:translateY(-50%)}
 .wrap{flex:1;min-height:0;display:flex;flex-direction:column;gap:14px;padding:14px 18px}
 .grid{flex:1;min-height:0;align-items:stretch;gap:18px}
 #camcard{display:flex;flex-direction:column;min-height:0}
 .camhead{margin-bottom:8px}
 #cam{flex:1;min-height:0;height:100%;width:100%;object-fit:contain}
 .camhead .chips{margin:0}
 .side{min-height:0;overflow:auto;gap:14px;scrollbar-width:none;align-content:start}
 .side::-webkit-scrollbar{display:none}
 #icon{min-height:0;margin:2px 0}#icon svg{height:clamp(28px,5vh,60px);width:auto}
 #label{font-size:clamp(18px,3.4vh,30px);margin:2px 0}#mode{font-size:18px;margin-top:2px}
 #fcls{font-size:clamp(16px,2.8vh,24px);margin:2px 0 4px}#fcsub{font-size:18px}
 .card{padding:10px 12px}h3{margin-bottom:6px}.ai .row{margin-bottom:5px;font-size:19px}.pbar{height:12px}
 .sensors{flex:none;grid-template-columns:repeat(5,1fr);gap:12px}
 .sc .n{font-size:18px}.sc .v{font-size:clamp(14px,2.4vh,22px);margin:3px 0}.sc .t{font-size:16px;min-height:0}.sc .pbar{margin-top:2px}.sc{padding:8px 12px}
 footer{flex:none;padding:7px 10px;font-size:11px}footer small{display:none}
 #camcard:fullscreen{height:100%}
}
@media(min-width:981px) and (min-height:640px) and (max-height:800px){#icon{display:none}.ai .row{font-size:17px;margin-bottom:3px}#mode{font-size:16px}}
.camhead .chips{display:flex;flex-wrap:wrap;gap:6px;margin:0}
</style></head><body>
<div class="off-banner px" id="offline" style="font-size:12px">SERVER TIDAK TERJANGKAU</div>
<header class="hero">
  <div class="sun" id="hsun"></div><div class="cloud" id="hcloud"></div>
  <div class="tag px">IOT PROJECT · COMPUTER VISION + IoT</div>
  <h1 class="px">SkyFeel</h1>
</header>
<div class="wrap">
  <section class="grid">
    <article class="card" id="camcard">
      <div class="camhead"><h3 class="px">KAMERA LIVE</h3><div class="chips"><span class="chip" id="camchip">KAMERA</span><span class="chip" id="senchip">SENSOR</span><span class="chip" id="clock">--:--:--</span></div><span><button id="fm">LOGIKA FUSI</button> <button id="fs">LAYAR PENUH</button></span></div>
      <img id="cam" src="/video_feed" alt="kamera langit">
    </article>
    <aside class="side">
      <article class="card" id="nowcard">
        <div class="lbl px" style="font-size:12px">CUACA SAAT INI</div>
        <div id="icon"></div><div id="label" class="px">-</div><div id="mode">memuat...</div>
      </article>
      <article class="card dark">
        <h3 class="px">PREDIKSI 30 MENIT</h3>
        <div id="fcls" class="px">-</div><div id="fcsub">-</div>
        <div id="warn" class="px" style="font-size:13px">MAU HUJAN</div>
      </article>
      <article class="card ai"><h3 class="px">TEBAKAN KAMERA (AI)</h3><div id="top"></div></article>
    </aside>
  </section>

  <section class="sensors">
    <article class="card sc" style="background:var(--green)"><div class="n">SUHU</div><div class="v px" id="t">-</div></article>
    <article class="card sc" style="background:var(--blue)"><div class="n">KELEMBAPAN</div><div class="v px" id="h">-</div><div class="pbar"><i id="hb"></i></div></article>
    <article class="card sc" style="background:var(--yel)"><div class="n">CAHAYA <span class="t" id="lt"></span></div><div class="v px" id="l">-</div><div class="pbar"><i id="lb"></i></div></article>
    <article class="card sc" style="background:var(--sal)"><div class="n">HUJAN <span class="t" id="rt"></span></div><div class="v px" id="r">-</div><div class="pbar"><i id="rb"></i></div></article>
    <article class="card sc" style="background:var(--lil)"><div class="n">UV INDEX <span class="t" id="ut"></span></div><div class="v px" id="u">-</div></article>
  </section>


</div>
<div class="modal" id="modal"><article class="card dark fusi">
      <h3 class="px">LOGIKA FUSI</h3>
      <!-- Angka di bawah mengikuti konstanta di live_server.py (RAIN_WET, DARK, MIN_CONF, HUJAN_CAM_MIN). Ubah di sini jika kamu mengubahnya. -->
      <ul>
        <li>Sensor hujan basah 40% ke atas<b>HUJAN</b></li>
        <li>Cahaya di bawah 8%<b>MALAM (kamera tidak dinilai)</b></li>
        <li>AI ragu (keyakinan di bawah 55%)<b>PAKAI TEBAKAN SENSOR</b></li>
        <li>AI bilang hujan, sensor kering, keyakinan di bawah 70%<b>MENDUNG</b></li>
        <li>Kamera putus<b>SENSOR SAJA (otomatis)</b></li>
      </ul>
      <div style="text-align:right;margin-top:8px"><button id="closem">TUTUP</button></div>
    </article></div>
<footer class="px">CEK LANGIT, CEK SENSOR!<small>SkyFeel · prediksi berbasis tren, bukan jaminan</small></footer>
<script>
const $=id=>document.getElementById(id);
function pix(rows,pal,s){let r='';rows.forEach((row,y)=>[...row].forEach((c,x)=>{if(pal[c])r+='<rect x="'+x+'" y="'+y+'" width="1" height="1" fill="'+pal[c]+'"/>'}));
 return '<svg viewBox="0 0 '+rows[0].length+' '+rows.length+'" shape-rendering="crispEdges" width="'+rows[0].length*s+'" height="'+rows.length*s+'">'+r+'</svg>'}
const SUN=["....y....",".y..y..y.","...yyy...","..yyyyy..","y.yyyyy.y","..yyyyy..","...yyy...",".y..y..y.","....y...."];
const CLOUD=["....ww......","...wwww.ww..",".wwwwwwwwww.","wwwwwwwwwwww","wwwwwwwwwwww",".gggggggggg."];
const RAIN=["....kk......","...kkkk.kk..",".kkkkkkkkkk.","kkkkkkkkkkkk","kkkkkkkkkkkk",".dddddddddd.","..b...b...b.",".b...b...b..","..b...b...b."];
const MOON=["...mmmm..","..mmm....",".mmm.....",".mmm.....",".mmm.....",".mmm.....","..mmm....","...mmmmm.","....mmm.."];
const PAL={y:'#ffc82a',w:'#ffffff',g:'#c3d0de',k:'#8ea3b8',d:'#6f8499',b:'#2f7fd1',m:'#ffe9a0'};
const ICON={sun:pix(SUN,PAL,8),cloud:pix(CLOUD,PAL,8),rain:pix(RAIN,PAL,8),moon:pix(MOON,PAL,8)};
$('hsun').innerHTML=pix(SUN,PAL,9);$('hcloud').innerHTML=pix(CLOUD,{w:'#fff',g:'#161a3d'},11);
const THEME={Cerah:['#ffdf66','#161a3d','sun'],Mendung:['#cfd9e6','#161a3d','cloud'],Hujan:['#7cc4f2','#161a3d','rain'],Malam:['#1b2150','#ffffff','moon']};
function chip(id,ok,name){const e=$(id);e.textContent=name+' '+(ok?'ON':'OFF');e.className='chip '+(ok?'on':'off')}
function bar(id,p){$(id).style.width=Math.max(0,Math.min(100,p))+'%'}
function uvCat(v){if(v>13)return['TIDAK WAJAR: CEK SENSOR','#c0301f'];if(v>=11)return['EKSTREM','#7a2fbf'];if(v>=8)return['SANGAT TINGGI','#c0301f'];
 if(v>=6)return['TINGGI','#d9730d'];if(v>=3)return['SEDANG','#9a7b00'];return['RENDAH','#2f9e44']}
let lastIcon='';
async function tick(){
 try{
  const s=await(await fetch('/state')).json();
  $('offline').style.display='none';
  const th=THEME[s.label]||['#fff3dc','#161a3d','cloud'];
  $('nowcard').style.background=th[0];$('nowcard').style.color=th[1];
  if(lastIcon!==th[2]){$('icon').innerHTML=ICON[th[2]];lastIcon=th[2]}
  $('label').textContent=String(s.label).toUpperCase();
  $('mode').textContent=s.mode+(s.label==='Malam'?' | gelap: tebakan kamera tidak dipakai':'');
  chip('camchip',s.camera_ok,'KAMERA');chip('senchip',s.sensor_ok,'SENSOR');
  const x=s.sensors||{};
  $('t').textContent=x.temp!=null?x.temp.toFixed(1)+' C':'-';
  $('h').textContent=x.hum!=null?x.hum.toFixed(0)+'%':'-';bar('hb',x.hum||0);
  $('l').textContent=x.light!=null?x.light.toFixed(0)+'%':'-';bar('lb',x.light||0);
  $('lt').textContent=x.light==null?'':(x.light<8?'GELAP':x.light<40?'REDUP':'TERANG');
  $('r').textContent=x.rain!=null?x.rain.toFixed(0)+'%':'-';bar('rb',x.rain||0);
  $('rt').textContent=x.rain==null?'':(x.rain>=40?'BASAH':'KERING');
  if(x.uv!=null){const c=uvCat(x.uv);$('u').textContent=x.uv.toFixed(1);$('ut').textContent=c[0];$('ut').style.color=c[1]}
  else{$('u').textContent='-';$('ut').textContent=''}
  const f=s.forecast||{};
  if(f.ready){$('fcls').textContent=String(f.cls).toUpperCase();$('fcsub').textContent=f.text;
   $('warn').style.display=(f.cls==='Hujan'&&s.label!=='Hujan')?'block':'none'}
  else{$('fcls').textContent='...';$('fcsub').textContent=f.text||'Prediksi: menunggu data';$('warn').style.display='none'}
  const top=s.top3||[];
  $('top').innerHTML=top.length?top.map((a,i)=>'<div class="row'+(i==0?' top':'')+'">'+a[0]+' '+a[1]+'%<div class="pbar"><i style="width:'+a[1]+'%"></i></div></div>').join(''):'<div>Kamera tidak terhubung</div>';
  $('clock').textContent=new Date().toLocaleTimeString('id-ID');
 }catch(e){$('offline').style.display='block'}
}
$('fs').onclick=()=>{const c=$('camcard');if(document.fullscreenElement)document.exitFullscreen();else if(c.requestFullscreen)c.requestFullscreen()};
$('fm').onclick=()=>$('modal').classList.add('open');$('closem').onclick=()=>$('modal').classList.remove('open');
$('modal').onclick=e=>{if(e.target===$('modal'))$('modal').classList.remove('open')};
document.onkeydown=e=>{if(e.key==='Escape')$('modal').classList.remove('open')};
setInterval(tick,1000);tick();
</script></body></html>
"""


@app.route("/")
def index():
    return Response(HTML, mimetype="text/html")


if __name__ == "__main__":
    print(f"Sumber kamera: {SOURCE} ({cam.kind})")
    cam.start()
    threading.Thread(target=infer_loop, daemon=True).start()
    print("Dashboard: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
