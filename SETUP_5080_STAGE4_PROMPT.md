# Prompt stage 4 for the 5080 (paste everything between the two lines, or tell Claude to read this file)

---

Lanjut ke tahap 4 (Amendment A2). Baca bagian "Amendment A2" di
`research_integration/strong_method/PROTOCOL_PARITY_5080.md`. Isinya: 5080 sekarang menjadi lingkungan evaluasi
mandiri, dan gerbangnya berubah. Balas singkat dalam Bahasa Indonesia. Jalankan satu job GPU dalam satu waktu. Setelah
setiap langkah, laporkan hasilnya dan **berhenti, tunggu "lanjut"**.

Commit dulu log smoke kemarin (SMOKE dan SMOKE_A1) dan catatan decode_check ke branch `setup-5080`. Jangan ubah kode.

## 1. DOCO+P1 seed 1, Places365, 15 domain (GPU, sekitar 25 menit)
```
python -B -m research_integration.port_5080.build_p1 --stream places365 --output-root /media/aisya/Data/DOCO_5080/P1CACHE
```
Laporkan rata-rata ACC dan AUROC-energi dari 15 domain (dari metrics.json: `acc`, `auc_energy`), lalu cek gerbang
**Sanity**: ACC harus di [64.21, 66.95] dan AUROC-energi di [79.94, 83.34]. Hasil compare_p1 cukup dicatat sebagai
info, bukan gerbang.

## 2. Stage B: konsistensi harness (GPU, sekitar 3 menit)
`bash research_integration/port_5080/run_stream_linux.sh places365 A0 1 main 0 1`
Gerbang bitwise milik harness harus lolos.

## 3. VRDD seed 1 Places365 (GPU, sekitar 50 menit)
```
bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR 1 main
bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR_ALL 1 main
python -B -m research_integration.port_5080.paired --p1-root "$VRDD_P1_ROOT" --runs-root "$VRDD_WORK_ROOT/DOCO_SM/runs" --stream places365 --seed 1 --tag main --out research_integration/port_5080/PAIRED_5080_places365_s1.json
```
Cek gerbang **Main**, memakai `d_vs_DOCO_energy`: ΔACC > 0, ΔAUROC > 0, dan ΔH di [1.15, 3.99]. Laporkan juga
`d_vs_DOCO_entropy`.

## 4. Laporan
Isi bagian "A2" di `SETUP_5080_REPORT.md` dengan tabel DOCO, VRDD-K1, dan Δ, verdict Sanity/B/Main, serta waktu per
domain. Commit ke `setup-5080`, push, lalu berhenti.

---
