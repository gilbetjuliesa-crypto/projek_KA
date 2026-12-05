import glob
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2

MODEL_GURU = "yolov8s.pt"
MODEL_AWAL = "yolov8s.pt"
FILE_HASIL = "best.pt"
NAMA = ["mobil", "motor", "bus", "truk"]
PETA = {2: 0, 3: 1, 5: 2, 7: 3}
JEDA_DETIK = 1
MAKS_GAMBAR = 200
KONF_LABEL = 0.30
RASIO_VAL = 0.2
EPOCH = 5
IMGSZ = 640
BATCH = 8
DATASET = "dataset"
FILE_STATUS = "latih_status.json"
FILE_HASH = "latih_hash.txt"


def hash_video(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()[:12]


def _status(tahap, pesan, epoch=0, total=0, **lain):
    data = {"tahap": tahap, "pesan": pesan, "epoch": epoch,
            "total": total, "waktu": time.time(), **lain}
    try:
        with open(FILE_STATUS + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(FILE_STATUS + ".tmp", FILE_STATUS)
    except OSError:
        pass
    print(f"[latih] {tahap}: {pesan}", flush=True)


# Mengambil frame dari video
def ambil_frame(video):
    keluar = Path(DATASET) / "semua" / "images"
    keluar.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)

    if not cap.isOpened():
        raise RuntimeError(f"Video tidak bisa dibuka: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    langkah = max(1, int(fps * JEDA_DETIK))
    if total:
        langkah = max(langkah, total // MAKS_GAMBAR)

    awalan, i, simpan = f"video_{hash_video(video)}", 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % langkah == 0:
            cv2.imwrite(str(keluar / f"{awalan}_{i:06d}.jpg"), frame)
            simpan += 1
        i += 1

    cap.release()
    return simpan


# Membuat dataset dan label otomatis
def buat_dataset():
    from ultralytics import YOLO

    gambar = sorted(glob.glob(f"{DATASET}/semua/images/*.jpg"))
    if len(gambar) < 10:
        raise RuntimeError(f"Gambar terlalu sedikit ({len(gambar)}).")

    for bagian in ("train", "val"):
        shutil.rmtree(f"{DATASET}/{bagian}", ignore_errors=True)

    n_val = max(1, int(len(gambar) * RASIO_VAL))
    pembagian = [("val", gambar[-n_val:]), ("train", gambar[:-n_val])]
    guru = YOLO(MODEL_GURU)

    for nama_bagian, daftar in pembagian:
        di, dl = (Path(DATASET) / nama_bagian / x for x in ("images", "labels"))
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)

        for selesai, p in enumerate(daftar, 1):
            hasil = guru.predict(p, imgsz=960, conf=KONF_LABEL,
                                 classes=list(PETA), verbose=False)[0]
            baris = [
                f"{PETA[int(b.cls[0])]} " +
                " ".join(f"{v:.6f}" for v in b.xywhn[0].tolist())
                for b in hasil.boxes
            ]
            shutil.copy(p, di)
            (dl / f"{Path(p).stem}.txt").write_text(
                "\n".join(baris), encoding="utf-8"
            )

            if selesai % 10 == 0:
                _status("melabel", f"Memberi label otomatis {selesai}/{len(daftar)} gambar")

    isi = (f"path: {Path(DATASET).resolve().as_posix()}\n"
           "train: train/images\nval: val/images\n\nnames:\n")
    isi += "".join(f"  {i}: {nama}\n" for i, nama in enumerate(NAMA))
    (Path(DATASET) / "data.yaml").write_text(isi, encoding="utf-8")
    return len(gambar)

def siapkan_dataset_resume():
    data_yaml = Path(DATASET) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError("dataset/data.yaml tidak ditemukan.")

    for bagian in ("train", "val"):
        folder = Path(DATASET) / bagian
        images, labels = folder / "images", folder / "labels"
        if not images.exists() or not labels.exists():
            raise FileNotFoundError(f"Folder dataset {bagian} tidak lengkap.")

        nama_gambar = {p.stem for p in images.glob("*.jpg")}
        nama_label = {p.stem for p in labels.glob("*.txt")}
        if not nama_gambar or nama_gambar != nama_label:
            raise RuntimeError(f"Gambar dan label {bagian} tidak cocok.")

    isi = (f"path: {Path(DATASET).resolve().as_posix()}\n"
           "train: train/images\nval: val/images\n\nnames:\n")
    isi += "".join(f"  {i}: {nama}\n" for i, nama in enumerate(NAMA))
    data_yaml.write_text(isi, encoding="utf-8")

def cari_checkpoint_resume(checkpoint=None):
    if checkpoint:
        path = Path(checkpoint)
    else:
        daftar = glob.glob("runs/detect/latih_*/weights/last.pt")
        daftar = [p for p in daftar if os.path.getsize(p) > 0]
        if not daftar:
            raise FileNotFoundError("Checkpoint last.pt tidak ditemukan.")
        path = Path(max(daftar, key=os.path.getmtime))

    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")
    return str(path.resolve())

def latih(checkpoint=None):
    from ultralytics import YOLO

    model = YOLO(checkpoint or (FILE_HASIL if os.path.exists(FILE_HASIL) else MODEL_AWAL))

    def tiap_epoch(trainer):
        nomor = trainer.epoch + 1
        _status("melatih", f"Epoch {nomor}/{trainer.epochs}",
                nomor, trainer.epochs)

    model.add_callback("on_train_epoch_end", tiap_epoch)

    if checkpoint:
        model.train(resume=True, data=str(Path(DATASET, "data.yaml").resolve()))
    else:
        nama_run = "latih_" + time.strftime("%Y%m%d_%H%M%S")
        model.train(
            data=f"{DATASET}/data.yaml", epochs=EPOCH, imgsz=IMGSZ,
            batch=BATCH, workers=0, project="runs/detect",
            name=nama_run, exist_ok=True
        )

    terbaik = Path(model.trainer.best)
    if not terbaik.exists():
        terbaik = Path(model.trainer.last)
    if not terbaik.exists():
        raise FileNotFoundError("File hasil training tidak ditemukan.")

    map50 = model.trainer.metrics.get("metrics/mAP50(B)", 0)
    if os.path.exists(FILE_HASIL):
        shutil.copy(FILE_HASIL, "best_sebelumnya.pt")
    shutil.copy(terbaik, FILE_HASIL)

    return (str(model.trainer.save_dir), round(float(map50), 3),
            model.trainer.epoch + 1, model.trainer.epochs)

def jalankan(video):
    try:
        _status("mengambil frame", "Mengambil frame dari video...")
        n = ambil_frame(video)
        _status("mengambil frame", f"{n} frame diambil")
        _status("melabel", "Memberi label otomatis...")
        total = buat_dataset()
        _status("melatih", f"Mulai training ({total} gambar)", 0, EPOCH)

        folder, map50, epoch, total_epoch = latih()
        Path(FILE_HASH).write_text(hash_video(video), encoding="utf-8")
        _status("selesai", f"Training selesai. Hasil: {folder}",
                epoch, total_epoch, folder=folder, map50=map50)
    except Exception as e:
        _status("gagal", f"{type(e).__name__}: {e}")
        raise

def lanjutkan_training(checkpoint=None):
    try:
        _status("persiapan", "Memeriksa dataset dan checkpoint...")
        siapkan_dataset_resume()
        checkpoint = cari_checkpoint_resume(checkpoint)
        _status("melatih", f"Melanjutkan dari checkpoint: {checkpoint}")

        folder, map50, epoch, total_epoch = latih(checkpoint)
        _status("selesai", f"Training selesai. Hasil: {folder}",
                epoch, total_epoch, folder=folder, map50=map50)
    except Exception as e:
        _status("gagal", f"{type(e).__name__}: {e}")
        raise

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "--resume":
        jalankan(sys.argv[1])
    else:
        checkpoint = sys.argv[2] if len(sys.argv) > 2 else None
        lanjutkan_training(checkpoint)