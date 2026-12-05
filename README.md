# Lampu Lalu Lintas Adaptif - Kelompok 5 (PAM)

Lampu lalu lintas yang durasi hijaunya menyesuaikan kepadatan kendaraan tiap jalur (Utara, Timur, Selatan, Barat).
Kendaraan dihitung dari video CCTV (YOLOv8) atau dari simulasi acak, lalu diputuskan dengan Frame + Production Rules.

## Cara menjalankan

```bash
pip install flask opencv-python ultralytics
python app.py
```

Buka "web lokalnya"di browser.

1. Pilih video (mis. `Bellevue_116th_NE12th__2017-09-11_15-08-36.mp4`), lalu klik **Unggah Video**.
2. Klik **Gunakan Simulasi** untuk kembali ke data acak.
3. Kecepatan simulasi bisa diatur 1x / 2x / 5x / 10x.

> Model `yolov8s.pt` harus ada di folder utama (otomatis terunduh saat pertama dijalankan jika ada internet).

## Aturan keputusan

| Jumlah kendaraan | Kepadatan | Prioritas | Hijau  |
| ---------------- | --------- | --------- | ------ |
| 0 - 10           | Sepi      | Normal    | 15 dtk |
| 11 - 20          | Sedang    | Normal    | 30 dtk |
| > 20             | Padat     | Tinggi    | 60 dtk |

Jalur yang dapat hijau dipilih dari jumlah kendaraan, bonus prioritas tinggi (+15), dan lama menunggu (agar tidak kelaparan). Di panel, baris "Rule" menunjukkan rule yang menyala tiap jalur.

## Struktur file

| File                                | Peran                                                              | Algoritma KA                            |
| ----------------------------------- | ------------------------------------------------------------------ | --------------------------------------- |
| `Core/frame.py`                     | Frame State_Jalur (slot & filler)                                  | Representasi pengetahuan: Frame         |
| `Core/rules.py`                     | Rule R1-R8 (IF-THEN)                                               | Production Rules                        |
| `Core/inference.py`                 | Mesin inferensi                                                    | Forward Chaining                        |
| `Core/sumber.py`                    | Input: simulasi acak (Poisson + burst) atau video                  | Computer vision (YOLOv8, cadangan MOG2) |
| `Core/controller.py`                | Memanggil forward chaining, pilih jalur, siklus hijau-kuning-merah | Heuristik prioritas + aging             |
| `Core/latih.py`                     | Training model dari video (opsional)                               | -                                       |
| `app.py` + `templates/` + `static/` | Web real-time                                                      | Output                                  |

## Pengaturan penting

| Pengaturan                             | File             | Fungsi                                                        |
| -------------------------------------- | ---------------- | ------------------------------------------------------------- |
| `ROI`                                  | `Core/sumber.py` | Area hitung tiap jalur                                        |
| `KONF_YOLO`, `UKURAN_YOLO`, `IOU_YOLO` | `Core/sumber.py` | Sensitivitas deteksi (turunkan `UKURAN_YOLO` ke 960 jika lag) |
| `TAMPIL_LUAR_ROI`                      | `Core/sumber.py` | Kotak merah = terdeteksi tapi di luar area jalur              |
| `LATIH_OTOMATIS`                       | `app.py`         | `False` = tidak ada training otomatis                         |
| `PAKAI_HASIL_LATIH`                    | `Core/sumber.py` | `True` = pakai `best.pt` hasil training                       |

## Catatan

- Training itu opsional. Video yang sama dan sudah pernah dilatih tidak dilatih ulang (dicek lewat `latih_hash.txt`).
- Jangan hapus `best.pt` dan `latih_hash.txt` jika tidak ingin training diulang.
- Folder `dataset/` dan `runs/` dibuat otomatis oleh training dan boleh dihapus.
