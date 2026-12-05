import math
import random
import cv2


def _poisson(lam):
    batas = math.exp(-lam)
    k = 0
    p = 1.0
    while p > batas:
        k += 1
        p *= random.random()
    return k - 1


class SumberSimulasi:
    def perbarui(self, frames, aktif, fase):
        for f in frames:
            if f.Nama_Jalur == aktif and fase == "HIJAU":
                keluar = random.randint(1, 3)
                f.Jumlah_Kendaraan = max(0, f.Jumlah_Kendaraan - keluar)
            else:
                masuk = _poisson(0.8)
                burst = random.randint(3, 6) if random.random() < 0.08 else 0
                f.Jumlah_Kendaraan += masuk + burst


class SumberVideo:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=40, detectShadows=False
        )

    def perbarui(self, frames, aktif, fase):
        if not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret:
                return

        fgmask = self.bg.apply(frame)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, (3, 3))
        h, w = fgmask.shape
        mid_y, mid_x = h // 2, w // 2

        zona = [
            fgmask[0:mid_y, 0:mid_x],
            fgmask[0:mid_y, mid_x:w],
            fgmask[mid_y:h, 0:mid_x],
            fgmask[mid_y:h, mid_x:w],
        ]

        for f, reg in zip(frames, zona):
            contours, _ = cv2.findContours(
                reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            f.Jumlah_Kendaraan = sum(1 for c in contours if cv2.contourArea(c) > 300)