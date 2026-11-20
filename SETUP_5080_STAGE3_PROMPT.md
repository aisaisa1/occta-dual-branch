# Prompt stage 3 for the 5080 (paste everything between the two lines)

---

Lanjut ke setup tahap 3: port Linux dan gerbang paritas. Balas dalam Bahasa Indonesia, singkat. Setiap stage GPU
dijalankan satu per satu. Setelah setiap stage, laporkan hasilnya lalu **berhenti dan tunggu "lanjut"**.

## 0. Persiapan (CPU)
- `git pull` di main, lalu rebase atau merge `setup-5080` di atasnya.
- Baca `research_integration/strong_method/PROTOCOL_PARITY_5080.md`. Protokol ini **sudah dibekukan oleh PC 3060**, jadi
  jangan ditulis ulang. `PROTOCOL_PARITY_5080.md` versi tulisanmu sendiri tidak diperlukan lagi.
- Baca `research_integration/port_5080/*.py`. Semua path Windows ditangani di memori; kode harness tidak diedit.
- Root data: `VRDD_DATA_ROOT="/media/aisya/Data/Dual Branch/data"`. Spasi di path aman untuk kode port, karena semua path
  diteruskan sebagai objek `Path` atau argumen list, tanpa shell. Di perintah shell, selalu pakai tanda kutip
  `"$VRDD_DATA_ROOT"`. Tidak perlu symlink.
- Stage A–C hanya memakai aliran Places365, yang butuh `data/ImageNet` (source stats), `data/ImageNet-C` (severity 5),
  dan `data/PLACES365-C`. ImageNet-C sudah lengkap (75 sel × 50.000) tetapi masih ada di `_incomplete/`. **Pindahkan
  `_incomplete/ImageNet-C` ke `data/ImageNet-C` sekarang** (disk sama, jadi `mv`). Cek ulang jumlah filenya: 15 korupsi
  severity 5, masing-masing 50.000. Dataset lain tidak dibutuhkan untuk tahap ini.
- Salin `research_integration/port_5080/env_5080.example.sh` ke `env_5080.sh` (jangan di-commit), sesuaikan path,
  lalu `source`.
- Salin `research_integration/strong_method/artifacts/src_stats_*.pt` ke `$VRDD_WORK_ROOT/DOCO_SM/`.
- Uji CPU:
  - `python -B -c "from research_integration.port_5080 import linux_paths as L, build_p1 as B; ..."`;
  - untuk 3 path pertama dan 2 path `smoke_` di daftar `places365` domain 00, `L.to_linux(p)` harus mengarah ke file
    yang ada;
  - `B.load_lists('places365')` harus lolos pengecekan hash (`build_p1.main` melakukannya otomatis sebelum GPU).

## 1. Smoke (GPU, sekitar 5 menit)
```
python -B -m research_integration.port_5080.build_p1 --stream places365 --output-root /media/aisya/Data/DOCO_5080/SMOKE --smoke-domains 1
python -B -m research_integration.port_5080.compare_p1 --stream places365 --p1-root /media/aisya/Data/DOCO_5080/SMOKE/P1
```
Laporkan:
- ΔACC dan ΔAUROC-energi untuk domain 00;
- kesepakatan prediksi dan routing per sampel;
- apakah hash prompt awal dan source stats di INITIAL_STATE sama dengan 3060;
- waktu domain dan VRAM puncak.

Berhenti di sini.

## 2. Stage A (GPU): cache P1 Places365 penuh, 15 domain
```
python -B -m research_integration.port_5080.build_p1 --stream places365 --output-root /media/aisya/Data/DOCO_5080/P1CACHE
python -B -m research_integration.port_5080.compare_p1 --stream places365 --p1-root /media/aisya/Data/DOCO_5080/P1CACHE/P1 --out research_integration/port_5080/PARITY_A_places365.json
```
Keputusan PASS/FAIL mengikuti protokol. Kalau FAIL, berhenti dan diagnosis. Jangan lanjut.

## 3. Stage B (GPU): konsistensi harness di 5080
`bash research_integration/port_5080/run_stream_linux.sh places365 A0 1 main 0 1`
Gerbang bitwise milik harness harus lolos di semua batch.

## 4. Stage C (GPU): VRDD
```
bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR 1 main
bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR_ALL 1 main
python -B -m research_integration.port_5080.compare_runs --runs $VRDD_WORK_ROOT/DOCO_SM/runs/main/places365
```

## 5. Laporan
Tulis `SETUP_5080_REPORT.md` bagian "Paritas" (tabel per domain, verdict A/B/C). Commit ke `setup-5080`
bersama `PARITY_A_places365.json` dan log ringkas. Push ke `setup-5080`, lalu berhenti.

---
