from dataclasses import dataclass, field
from typing import Optional

ARAH = ["Utara", "Selatan", "Timur", "Barat"]

@dataclass
class StateJalur:
    ID_Jalur: str
    Jumlah_Kendaraan: int = 0
    Bobot_Kendaraan: int = 0
    Kategori_Kepadatan: Optional[str] = None
    Status_Prioritas: Optional[str] = None
    Durasi_Lampu_Hijau: Optional[int] = None
    tunggu: int = 0
    jejak: list = field(default_factory=list)

    @property
    def Nama_Jalur(self):
        return self.ID_Jalur

    def reset_kesimpulan(self):
        self.Kategori_Kepadatan = self.Status_Prioritas = self.Durasi_Lampu_Hijau = None
        self.jejak = []
