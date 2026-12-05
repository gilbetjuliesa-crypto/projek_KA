from Core.frame import StateJalur
from Core.inference import forward_chaining

URUTAN = ["Utara", "Timur", "Selatan", "Barat"]
BONUS_PRIORITAS = 15
DURASI_KUNING = 3
DURASI_MERAH = 1


class Kontroler:
    def __init__(self):
        self.frames = [StateJalur(nama) for nama in URUTAN]
        self.aktif, self.fase, self.sisa = None, "MERAH", 0
        self._infer_semua()

    def _infer_semua(self):
        for f in self.frames:
            forward_chaining(f)

    def _pilih_jalur(self):
        kandidat = [f for f in self.frames if f.ID_Jalur != self.aktif]
        kandidat = kandidat or self.frames
        return max(
            kandidat,
            key=lambda f: f.Bobot_Kendaraan
            + (BONUS_PRIORITAS if f.Status_Prioritas == "Tinggi" else 0)
            + f.tunggu
        )

    def langkah(self):
        self._infer_semua()

        for f in self.frames:
            if f.ID_Jalur != self.aktif or self.fase != "HIJAU":
                f.tunggu += 1

        if self.fase in ("HIJAU", "KUNING"):
            self.sisa -= 1
            if self.sisa <= 0:
                if self.fase == "HIJAU":
                    self.fase, self.sisa = "KUNING", DURASI_KUNING
                else:
                    self.fase, self.sisa = "MERAH", DURASI_MERAH
        else:
            terpilih = self._pilih_jalur()
            terpilih.tunggu = 0
            self.aktif, self.fase = terpilih.ID_Jalur, "HIJAU"
            self.sisa = terpilih.Durasi_Lampu_Hijau

    def snapshot(self):
        self._infer_semua()
        return {
            "fase": self.fase,
            "aktif": self.aktif,
            "sisa": self.sisa,
            "jalur": [{
                "Nama_Jalur": f.ID_Jalur,
                "Jumlah_Kendaraan": f.Jumlah_Kendaraan,
                "Bobot_Kendaraan": f.Bobot_Kendaraan,
                "Kategori_Kepadatan": f.Kategori_Kepadatan,
                "Status_Prioritas": f.Status_Prioritas,
                "Durasi_Lampu_Hijau": f.Durasi_Lampu_Hijau,
                "tunggu": f.tunggu,
                "jejak": ", ".join(f.jejak)
            } for f in self.frames]
        }