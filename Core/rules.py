from collections import namedtuple

Rule = namedtuple("Rule", "id slot kondisi nilai")
RULES = [
    Rule("R1", "Kategori_Kepadatan", lambda f: f.Bobot_Kendaraan <= 10, "Sepi"),
    Rule("R2", "Kategori_Kepadatan", lambda f: 10 < f.Bobot_Kendaraan <= 20, "Sedang"),
    Rule("R3", "Kategori_Kepadatan", lambda f: f.Bobot_Kendaraan > 20, "Padat"),
    Rule("R4", "Status_Prioritas", lambda f: f.Kategori_Kepadatan == "Padat", "Tinggi"),
    Rule("R5", "Status_Prioritas", lambda f: f.Kategori_Kepadatan not in (None, "Padat"), "Normal"),
    Rule("R6", "Durasi_Lampu_Hijau", lambda f: f.Status_Prioritas == "Tinggi", 60),
    Rule("R7", "Durasi_Lampu_Hijau", lambda f: f.Status_Prioritas == "Normal" and f.Kategori_Kepadatan == "Sedang", 30),
    Rule("R8", "Durasi_Lampu_Hijau", lambda f: f.Status_Prioritas == "Normal" and f.Kategori_Kepadatan == "Sepi", 15),
]
