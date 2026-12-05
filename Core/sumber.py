import math
import os
import random
import threading
import time
from collections import deque

import cv2
import numpy as np

REF_W, REF_H = 725, 406

ROI = {
    "Barat": [(0, 235), (60, 210), (110, 193), (170, 172), (232, 132), (232, 388), (0, 406)],
    "Utara": [(258, 124), (240, 0), (272, 0), (310, 33), (372, 58), (432, 84), (432, 90)],
    "Timur": [(444, 92), (480, 84), (540, 68), (552, 58), (562, 44), (574, 34), (594, 50), (612, 76), (614, 100), (608, 124), (592, 144), (588, 165), (598, 200)],
    "Selatan": [(366, 406), (361, 390), (430, 334), (520, 262), (601, 208), (620, 226), (640, 262), (725, 330), (725, 406)]
}

ABAIKAN = [(555, 242, 600, 290)]
TAMPIL_LUAR_ROI = True

MIN_LUAS = {"Barat": 400, "Utara": 80, "Timur": 120, "Selatan": 400}
MIN_LUAS_DEFAULT = 300
LUAS_MOBIL = {"Barat": 1500, "Utara": 200, "Timur": 300, "Selatan": 2500}
LUAS_MOBIL_DEFAULT = 800

SAMPEL_PER_DETIK = 5
LAJU_BELAJAR = 0.0005

PAKAI_YOLO = True
MODEL_YOLO = "yolov8s.pt"
UKURAN_YOLO = 1280
KONF_YOLO = 0.20
KELAS_KENDARAAN = [2, 3, 5, 7]
TOLERANSI_ROI = 6
HALUSKAN = 5
IOU_YOLO = 0.85

PERKIRAAN_GUMPALAN = True
LUAS_KOTAK_MOBIL = {"Barat": 1500, "Utara": 500, "Timur": 1000, "Selatan": 3800}
LUAS_KOTAK_DEFAULT = 1500
AMBANG_GUMPALAN = 1.8

PAKAI_HASIL_LATIH = False
FILE_HASIL_LATIH = "best.pt"
KELAS_HASIL_LATIH = [0, 1, 2, 3]

BOBOT_KENDARAAN_COCO = {2: 2, 3: 1, 5: 4, 7: 4}
BOBOT_KENDARAAN_LATIH = {0: 2, 1: 1, 2: 4, 3: 4}
BOBOT_MOG2 = 2

FPS_TAMPIL = 30
LEBAR_TAMPIL = 960
KUALITAS_JPEG = 80

_model = None
_sudah_coba = False
_kunci_model = threading.Lock()


def muat_model():
    global _model, _sudah_coba

    with _kunci_model:
        if _sudah_coba:
            return _model
        _sudah_coba = True

        if not PAKAI_YOLO:
            return None

        try:
            from ultralytics import YOLO

            hasil_latih = PAKAI_HASIL_LATIH and os.path.exists(FILE_HASIL_LATIH)
            nama = FILE_HASIL_LATIH if hasil_latih else MODEL_YOLO
            _model = YOLO(nama)
            _model.kelas_kami = list(KELAS_HASIL_LATIH if hasil_latih else KELAS_KENDARAAN)
            _model.bobot_kelas = BOBOT_KENDARAAN_LATIH if hasil_latih else BOBOT_KENDARAAN_COCO
            _model.predict(np.zeros((64, 64, 3), np.uint8), verbose=False)
            print(f"[sumber] Detektor YOLO aktif ({nama})")

        except Exception as e:
            _model = None
            print(f"[sumber] YOLO tidak dipakai, beralih ke MOG2 -> {e}")

        return _model


def ganti_model(path=FILE_HASIL_LATIH):
    global _model, _sudah_coba

    if not PAKAI_HASIL_LATIH:
        print("[sumber] PAKAI_HASIL_LATIH=False, model hasil training tidak dipasang")
        return None

    try:
        from ultralytics import YOLO

        baru = YOLO(path)
        baru.kelas_kami = list(KELAS_HASIL_LATIH)
        baru.bobot_kelas = BOBOT_KENDARAAN_LATIH

        with _kunci_model:
            _model, _sudah_coba = baru, True

        print(f"[sumber] Model hasil training dipasang ({path})")
        return baru

    except Exception as e:
        print(f"[sumber] Gagal memasang {path} -> {e}")
        return None


def _poisson(lam):
    batas, k, p = math.exp(-lam), 0, 1.0
    while p > batas:
        k += 1
        p *= random.random()
    return k - 1


class SumberSimulasi:
    def perbarui(self, frames, aktif, fase):
        for f in frames:
            if f.Nama_Jalur == aktif and fase == "HIJAU":
                f.Jumlah_Kendaraan = max(0, f.Jumlah_Kendaraan - random.randint(1, 3))
            else:
                masuk = _poisson(0.8)
                burst = random.randint(3, 6) if random.random() < 0.08 else 0
                f.Jumlah_Kendaraan += masuk + burst
            f.Bobot_Kendaraan = f.Jumlah_Kendaraan * BOBOT_MOG2


class SumberVideo:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=40, detectShadows=False
        )
        self.terakhir, self.antrean = None, []
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 120 else 30
        self.langkah = max(1, round(self.fps / SAMPEL_PER_DETIK))
        self.siap = False
        self._siapkan_latar()

        self.kecepatan, self.jalan = 1, True
        self.model, self.hasil = muat_model(), None
        self._riwayat, self._cache_poly = {}, {}
        self._mentah, self._id_mentah = None, 0
        self._kunci_mentah = threading.Lock()
        self._kond = threading.Condition()
        self._jpg, self._seq = None, 0
        self._t_baca = self._t_deteksi = None

        if self.cap.isOpened():
            self._t_baca = threading.Thread(target=self._pembaca, daemon=True)
            self._t_deteksi = threading.Thread(target=self._detektor, daemon=True)
            self._t_baca.start()
            self._t_deteksi.start()

    def _siapkan_latar(self):
        if not self.cap.isOpened():
            return

        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 10:
            return

        cuplikan = []
        for idx in np.linspace(0, total - 1, 15).astype(int):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, img = self.cap.read()
            if ok:
                cuplikan.append(img)

        if len(cuplikan) >= 5:
            latar = np.median(cuplikan, axis=0).astype(np.uint8)
            self.bg.apply(latar)
            self.bg.apply(latar, learningRate=1)
            self.siap = True

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _ambil(self):
        for _ in range(self.langkah - 1):
            if not self.cap.grab():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
        return frame if ret else None

    def perbarui(self, frames, aktif, fase):
        if self.hasil is None:
            return
        for f in frames:
            nama = f.Nama_Jalur
            f.Jumlah_Kendaraan = self.hasil["hitung"].get(nama, 0)
            f.Bobot_Kendaraan = self.hasil["bobot"].get(nama, 0)

    def _perbarui_lama(self, frames, aktif, fase):
        if not self.cap.isOpened():
            return

        paket = []
        for _ in range(SAMPEL_PER_DETIK):
            frame = self._ambil()
            if frame is None:
                return
            paket.append(self._proses(frame, frames))

        self.antrean, self.terakhir = paket, paket[-1]

    def _proses(self, frame, frames):
        fgmask = self.bg.apply(frame, learningRate=LAJU_BELAJAR if self.siap else -1)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, (3, 3))
        fgmask = cv2.morphologyEx(
            fgmask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )

        h, w = fgmask.shape
        skala = (w / REF_W) * (h / REF_H)

        for f in frames:
            nama = f.Nama_Jalur
            poly = ROI.get(nama)

            if poly is None:
                f.Jumlah_Kendaraan = f.Bobot_Kendaraan = 0
                continue

            pts = (np.array(poly) * [w / REF_W, h / REF_H]).astype(np.int32)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            contours, _ = cv2.findContours(
                cv2.bitwise_and(fgmask, mask),
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            batas = MIN_LUAS.get(nama, MIN_LUAS_DEFAULT) * skala
            satu_mobil = LUAS_MOBIL.get(nama, LUAS_MOBIL_DEFAULT) * skala
            valid = [c for c in contours if cv2.contourArea(c) > batas]
            total = 0

            cv2.polylines(frame, [pts], True, (255, 255, 255), 1)

            for c in valid:
                n = max(1, int(cv2.contourArea(c) / satu_mobil + 0.5))
                total += n
                x, y, bw, bh = cv2.boundingRect(c)
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

                if n > 1:
                    cv2.putText(frame, f"x{n}", (x + 3, y + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            f.Jumlah_Kendaraan = total
            f.Bobot_Kendaraan = total * BOBOT_MOG2
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(frame, f"{nama}: {total}", (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        return cv2.imencode(".jpg", frame)[1].tobytes()

    def _poligon(self, w, h):
        kunci = (w, h)
        if kunci not in self._cache_poly:
            self._cache_poly[kunci] = {
                nama: (np.array(poly) * [w / REF_W, h / REF_H]).astype(np.int32)
                for nama, poly in ROI.items()
            }
        return self._cache_poly[kunci]

    def _ambil_n(self, n):
        for _ in range(n - 1):
            if not self.cap.grab():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
        return frame if ret else None

    def _pembaca(self):
        periode = 1.0 / min(self.fps, FPS_TAMPIL)
        t_lalu, utang = time.perf_counter(), 0.0

        while self.jalan:
            t0 = time.perf_counter()
            utang = min(
                utang + (t0 - t_lalu) * self.fps * self.kecepatan,
                self.fps * self.kecepatan * 2
            )
            t_lalu = t0
            n = int(utang)

            if n < 1:
                time.sleep(0.002)
                continue

            utang -= n
            frame = self._ambil_n(n)
            if frame is None:
                time.sleep(0.05)
                continue

            with self._kunci_mentah:
                self._mentah, self._id_mentah = frame, self._id_mentah + 1

            jpg = cv2.imencode(
                ".jpg", self._gambar(frame),
                [cv2.IMWRITE_JPEG_QUALITY, KUALITAS_JPEG]
            )[1].tobytes()

            self.terakhir, self.antrean = jpg, [jpg]
            with self._kond:
                self._jpg, self._seq = jpg, self._seq + 1
                self._kond.notify_all()

            sisa = periode - (time.perf_counter() - t0)
            if sisa > 0:
                time.sleep(sisa)

    def _gambar(self, frame):
        h, w = frame.shape[:2]
        sk = min(1.0, LEBAR_TAMPIL / w)
        img = (cv2.resize(frame, (int(w * sk), int(h * sk)),
                          interpolation=cv2.INTER_AREA)
               if sk < 1 else frame.copy())

        hasil = self.hasil
        for nama, pts in self._poligon(w, h).items():
            p = (pts * sk).astype(np.int32)
            cv2.polylines(img, [p], True, (255, 255, 255), 1)
            cx, cy = p.mean(axis=0).astype(int)
            jml = hasil["hitung"].get(nama, 0) if hasil else 0
            cv2.putText(img, f"{nama}: {jml}", (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if hasil:
            for nama, x1, y1, x2, y2, n in hasil["kotak"]:
                a, b = (int(x1 * sk), int(y1 * sk)), (int(x2 * sk), int(y2 * sk))
                warna = (0, 0, 255) if nama is None else (0, 255, 0)
                cv2.rectangle(img, a, b, warna, 1 if nama is None else 2)

                if nama is not None and n > 1:
                    cv2.putText(img, f"x{n}", (a[0] + 3, a[1] + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return img

    def _detektor(self):
        id_lalu = -1
        while self.jalan:
            with self._kunci_mentah:
                frame, fid = self._mentah, self._id_mentah

            if frame is None or fid == id_lalu:
                time.sleep(0.005)
                continue

            id_lalu = fid
            try:
                kotak, mentah, bobot_mentah = self._deteksi(frame)
            except Exception as e:
                print(f"[sumber] deteksi gagal: {e}")
                time.sleep(0.2)
                continue

            hitung, bobot = {}, {}
            for nama, jml in mentah.items():
                r = self._riwayat.setdefault(nama, deque(maxlen=HALUSKAN))
                r.append(jml)
                hitung[nama] = sorted(r)[(len(r) * 3) // 4]

                rb = self._riwayat.setdefault(f"bobot_{nama}", deque(maxlen=HALUSKAN))
                rb.append(bobot_mentah[nama])
                bobot[nama] = sorted(rb)[(len(rb) * 3) // 4]

            self.hasil = {"kotak": kotak, "hitung": hitung, "bobot": bobot}

    def _deteksi(self, frame):
        if self.model is not None:
            try:
                return self._deteksi_yolo(frame)
            except Exception as e:
                print(f"[sumber] YOLO error, beralih ke MOG2 -> {e}")
                self.model = None
        return self._deteksi_mog2(frame)

    def _deteksi_yolo(self, frame):
        h, w = frame.shape[:2]
        poly = self._poligon(w, h)
        toleransi = TOLERANSI_ROI * (w / REF_W)
        model = self.model
        kelas = getattr(model, "kelas_kami", KELAS_KENDARAAN)
        peta_bobot = getattr(model, "bobot_kelas", BOBOT_KENDARAAN_COCO)

        res = model.predict(
            frame, imgsz=UKURAN_YOLO, conf=KONF_YOLO,
            iou=IOU_YOLO, classes=kelas, verbose=False
        )[0]

        kelas_mobil = kelas[0]
        kotak = []
        hitung = {nama: 0 for nama in poly}
        bobot = {nama: 0 for nama in poly}
        sx, sy = w / REF_W, h / REF_H

        for b in res.boxes:
            x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
            id_kelas = int(b.cls[0])
            nilai_bobot = peta_bobot.get(id_kelas, 2)
            titik = ((x1 + x2) / 2, y1 + 0.75 * (y2 - y1))

            if any(ax1 * sx <= titik[0] <= ax2 * sx and
                   ay1 * sy <= titik[1] <= ay2 * sy
                   for ax1, ay1, ax2, ay2 in ABAIKAN):
                continue

            masuk = False
            for nama, pts in poly.items():
                if cv2.pointPolygonTest(pts, titik, True) < -toleransi:
                    continue

                n = 1
                if PERKIRAAN_GUMPALAN and id_kelas == kelas_mobil:
                    satu = LUAS_KOTAK_MOBIL.get(nama, LUAS_KOTAK_DEFAULT) * sx * sy
                    luas = (x2 - x1) * (y2 - y1)
                    if luas > AMBANG_GUMPALAN * satu:
                        n = max(2, int(luas / satu + 0.5))

                hitung[nama] += n
                bobot[nama] += n * nilai_bobot
                kotak.append((nama, x1, y1, x2, y2, n))
                masuk = True
                break

            if not masuk and TAMPIL_LUAR_ROI:
                kotak.append((None, x1, y1, x2, y2, 1))

        return kotak, hitung, bobot

    def _deteksi_mog2(self, frame):
        fgmask = self.bg.apply(frame, learningRate=LAJU_BELAJAR if self.siap else -1)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, (3, 3))
        fgmask = cv2.morphologyEx(
            fgmask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )

        h, w = fgmask.shape
        skala = (w / REF_W) * (h / REF_H)
        kotak, hitung, bobot = [], {}, {}

        for nama, pts in self._poligon(w, h).items():
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            contours, _ = cv2.findContours(
                cv2.bitwise_and(fgmask, mask),
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            batas = MIN_LUAS.get(nama, MIN_LUAS_DEFAULT) * skala
            satu_mobil = LUAS_MOBIL.get(nama, LUAS_MOBIL_DEFAULT) * skala
            total = 0

            for c in contours:
                luas = cv2.contourArea(c)
                if luas <= batas:
                    continue

                n = max(1, int(luas / satu_mobil + 0.5))
                total += n
                x, y, bw, bh = cv2.boundingRect(c)
                kotak.append((nama, x, y, x + bw, y + bh, n))

            hitung[nama], bobot[nama] = total, total * BOBOT_MOG2

        return kotak, hitung, bobot

    def ambil_jpeg(self, seq_lalu, timeout=1.0):
        with self._kond:
            self._kond.wait_for(
                lambda: self._seq != seq_lalu or not self.jalan, timeout
            )
            return self._seq, self._jpg

    def berhenti(self):
        self.jalan = False
        with self._kond:
            self._kond.notify_all()

        for t in (self._t_baca, self._t_deteksi):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=3)

        self.cap.release()