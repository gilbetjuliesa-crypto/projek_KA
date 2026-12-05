import threading, time, os, sys, json, shutil, subprocess
from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory, url_for
from Core.controller import Kontroler
from Core.sumber import SumberSimulasi, SumberVideo, muat_model, ganti_model
from Core.latih import hash_video

app = Flask(__name__)
kontroler, sumber, kunci = Kontroler(), SumberSimulasi(), threading.Lock()
konfig = {"speed": 1}

for f, n in zip(kontroler.frames, [25, 21, 7, 3]):
    f.Jumlah_Kendaraan = n

os.makedirs("uploads", exist_ok=True)

LATIH_OTOMATIS = True
proses_latih = None

def latih_berjalan():
    return proses_latih is not None and proses_latih.poll() is None

def sudah_dilatih(path):
    if not (os.path.exists("best.pt") and os.path.exists("latih_hash.txt")):
        return False
    try:
        with open("latih_hash.txt") as f:
            return f.read().strip() == hash_video(path)
    except OSError:
        return False

def mulai_latih(paksa=False):
    global proses_latih
    asal = os.path.join("uploads", "input.mp4")

    if latih_berjalan() or not os.path.exists(asal):
        return False
    if not paksa and sudah_dilatih(asal):
        return False

    salinan = os.path.join("uploads", "salinan_latih.mp4")
    shutil.copy2(asal, salinan)

    opsi = (
        {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
        if os.name == "nt"
        else {"preexec_fn": lambda: os.nice(10)}
    )

    log = open("latih_log.txt", "w", encoding="utf-8")
    proses_latih = subprocess.Popen(
        [sys.executable, os.path.join("Core", "latih.py"), salinan],
        stdout=log, stderr=subprocess.STDOUT, **opsi
    )
    return True

def baca_status_latih():
    try:
        with open("latih_status.json", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def pantau_latih():
    s0 = baca_status_latih()
    diterapkan = s0.get("waktu") if s0 else None

    while True:
        time.sleep(2)
        s = baca_status_latih()

        if s and s.get("tahap") == "selesai" and s.get("waktu") != diterapkan:
            diterapkan = s["waktu"]
            baru = ganti_model("best.pt")
            if baru is not None and isinstance(sumber, SumberVideo):
                sumber.model = baru

def loop():
    berikut = time.perf_counter()

    while True:
        with kunci:
            if hasattr(sumber, "kecepatan"):
                sumber.kecepatan = konfig["speed"]

            sumber.perbarui(kontroler.frames, kontroler.aktif, kontroler.fase)
            kontroler.langkah()

        berikut += 1 / konfig["speed"]
        jeda = berikut - time.perf_counter()

        if jeda > 0:
            time.sleep(jeda)
        else:
            berikut = time.perf_counter()

@app.route("/")
def index():
    path = os.path.join("uploads", "input.mp4")
    ada_video = isinstance(sumber, SumberVideo) and os.path.exists(path)
    versi = int(os.path.getmtime(path)) if ada_video else 0
    return render_template("index.html", speed=konfig["speed"], ada_video=ada_video, versi=versi)

@app.route("/video")
def video():
    return send_from_directory("uploads", "input.mp4", mimetype="video/mp4")

@app.route("/deteksi")
def deteksi():
    def aliran_mulus(src):
        seq = 0
        while src is sumber and src.jalan:
            seq, jpg = src.ambil_jpeg(seq)
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

    if isinstance(sumber, SumberVideo) and hasattr(sumber, "ambil_jpeg"):
        return Response(aliran_mulus(sumber), mimetype="multipart/x-mixed-replace; boundary=frame")

    def aliran():
        lama = None
        while isinstance(sumber, SumberVideo):
            paket = sumber.antrean

            if paket and paket is not lama:
                lama = paket
                jeda = (1 / konfig["speed"]) / len(paket)

                for jpg in paket:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    time.sleep(jeda)
            else:
                time.sleep(0.02)

    return Response(aliran(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/panel")
def panel():
    with kunci:
        s = kontroler.snapshot()

    if s["fase"] == "HIJAU":
        status = f"Hijau: {s['aktif']} ({s['sisa']} dtk lagi)"
    elif s["fase"] == "KUNING":
        status = f"Kuning: {s['aktif']} ({s['sisa']} dtk)"
    else:
        status = "Semua merah (memilih jalur...)"

    return render_template("panel.html", s=s, status=status)

@app.route("/speed", methods=["POST"])
def speed():
    konfig["speed"] = int(request.form["speed"])
    return redirect(url_for("index"), 303)

@app.route("/sumber", methods=["POST"])
def ganti_sumber():
    global sumber

    with kunci:
        if isinstance(sumber, SumberVideo):
            sumber.berhenti()

        if request.files.get("video"):
            path = os.path.join("uploads", "input.mp4")
            request.files["video"].save(path)
            sumber = SumberVideo(path)
        else:
            sumber = SumberSimulasi()

    if LATIH_OTOMATIS and isinstance(sumber, SumberVideo):
        mulai_latih()

    return redirect(url_for("index"), 303)

@app.route("/latih")
def latih_status():
    s = baca_status_latih() or {
        "tahap": "belum ada", "pesan": "Belum ada training",
        "epoch": 0, "total": 0
    }

    if s.get("tahap") not in ("selesai", "gagal", "belum ada") and not latih_berjalan():
        s = {
            "tahap": "terhenti",
            "pesan": "Training terhenti (program dimatikan?)",
            "epoch": 0, "total": 0
        }

    return jsonify(s)

@app.route("/latih/mulai", methods=["POST"])
def latih_mulai():
    mulai_latih(paksa=True)
    return redirect(url_for("index"), 303)

if __name__ == "__main__":
    threading.Thread(target=muat_model, daemon=True).start()
    threading.Thread(target=pantau_latih, daemon=True).start()

    if LATIH_OTOMATIS and not os.path.exists("best.pt"):
        mulai_latih()

    threading.Thread(target=loop, daemon=True).start()
    app.run(debug=False, threaded=True)
