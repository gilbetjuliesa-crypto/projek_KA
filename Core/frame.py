"""Representasi pengetahuan: Frame State_Jalur (Tugas 1)."""
from dataclasses import dataclass, field
from typing import Optional

ARAH = ["Utara", "Selatan", "Timur", "Barat"]


@dataclass
class StateJalur:
    ID_Jalur: str                                   # slot: lokasi jalur
    Jumlah_Kendaraan: int = 0                       # slot: hasil deteksi/hitung
    Kategori_Kepadatan: Optional[str] = None        # Sepi / Sedang / Padat
    Status_Prioritas: Optional[str] = None          # Normal / Tinggi
    Durasi_Lampu_Hijau: Optional[int] = None        # 15 / 30 / 60 detik
    tunggu: int = 0                                 # giliran yang dilewati (anti-kelaparan)
    jejak: list = field(default_factory=list)       # rule yang menyala

    def reset_kesimpulan(self):
        self.Kategori_Kepadatan = self.Status_Prioritas = self.Durasi_Lampu_Hijau = None
        self.jejak = []
