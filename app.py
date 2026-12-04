"""Server web (Python murni, tanpa JavaScript): thread latar menjalankan simulasi tiap detik,
halaman panel di-refresh otomatis oleh server lewat <meta refresh>."""
import threading, time, os
from flask import Flask, redirect, render_template, request, url_for
from core.controller import Kontroler
from core.sumber import SumberSimulasi, SumberVideo

app = Flask(__name__)
kontroler, sumber, kunci = Kontroler(), SumberSimulasi(), threading.Lock()
konfig = {"speed": 1}
for f, n in zip(kontroler.frames, [25, 21, 7, 3]):   # kondisi awal = contoh di laporan Tugas 1 & 3
    f.Jumlah_Kendaraan = n
os.makedirs("uploads", exist_ok=True)

def loop():
    while True:
        with kunci:
            sumber.perbarui(kontroler.frames, kontroler.aktif, kontroler.fase)
            kontroler.langkah()
        time.sleep(1 / konfig["speed"])


@app.route("/")
def index():
    return render_template("index.html", speed=konfig["speed"])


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
        if request.files.get("video"):                    # mode video
            path = os.path.join("uploads", "input.mp4")
            request.files["video"].save(path)
            sumber = SumberVideo(path)
        else:                                             # kembali ke simulasi
            sumber = SumberSimulasi()
    return redirect(url_for("index"), 303)


if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start()
    app.run(debug=False)
