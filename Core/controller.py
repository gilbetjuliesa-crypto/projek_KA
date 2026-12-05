from Core.rules import RULES


class StateJalur:
    def __init__(self, nama):
        self.Nama_Jalur = nama
        self.Jumlah_Kendaraan = 0
        self.Kategori_Kepadatan = None
        self.Status_Prioritas = None
        self.Durasi_Lampu_Hijau = 15
        self.waktu_tunggu = 0


def jalankan_inferensi(frame):
    for rule in RULES:
        if rule.kondisi(frame):
            setattr(frame, rule.slot, rule.nilai)


class Kontroler:
    def __init__(self):
        self.frames = [
            StateJalur("Utara"),
            StateJalur("Timur"),
            StateJalur("Selatan"),
            StateJalur("Barat"),
        ]
        self.aktif = None
        self.fase = "MERAH"
        self.sisa = 0
        self._infer_semua()

    def _infer_semua(self):
        for f in self.frames:
            jalankan_inferensi(f)

    def _pilih_jalur(self):
        kandidat = [f for f in self.frames if f.Nama_Jalur != self.aktif] or self.frames
        return max(
            kandidat,
            key=lambda f: (
                f.Jumlah_Kendaraan
                + (15 if f.Status_Prioritas == "Tinggi" else 0)
                + f.waktu_tunggu
            ),
        )

    def langkah(self):
        self._infer_semua()

        for f in self.frames:
            if not (f.Nama_Jalur == self.aktif and self.fase == "HIJAU"):
                f.waktu_tunggu += 1

        if self.fase == "HIJAU":
            self.sisa -= 1
            if self.sisa <= 0:
                self.fase = "KUNING"
                self.sisa = 3
        elif self.fase == "KUNING":
            self.sisa -= 1
            if self.sisa <= 0:
                self.fase = "MERAH"
                self.sisa = 1
        else:
            terpilih = self._pilih_jalur()
            terpilih.waktu_tunggu = 0
            self.aktif = terpilih.Nama_Jalur
            self.fase = "HIJAU"
            self.sisa = terpilih.Durasi_Lampu_Hijau

    def snapshot(self):
        self._infer_semua()
        return {
            "fase": self.fase,
            "aktif": self.aktif,
            "sisa": self.sisa,
            "jalur": [
                {
                    "Nama_Jalur": f.Nama_Jalur,
                    "Jumlah_Kendaraan": f.Jumlah_Kendaraan,
                    "Kategori_Kepadatan": f.Kategori_Kepadatan,
                    "Status_Prioritas": f.Status_Prioritas,
                    "Durasi_Lampu_Hijau": f.Durasi_Lampu_Hijau,
                    "waktu_tunggu": f.waktu_tunggu,
                }
                for f in self.frames
            ],
        }