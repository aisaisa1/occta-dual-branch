# CLOSED_SET: prompt evaluasi closed-set TIDAK dijalankan (syarat tidak terpenuhi)

Tanggal 2026-12-08. Syarat prompt: jalankan hanya kalau AUDIT_ICIP.md menyatakan file closed-set DOCO+P1 dan/atau
PACE ViT-only (F+K2) tidak ada. AUDIT_ICIP.md §1.4 menyatakan keduanya **ada**, per seed, di
`research_integration/port_5080/TABLES_PART3_5080.json` → `table3_per_seed` (commit `04fb2d0`, `occta/setup-5080`).
Karena itu tidak ada run baru dan tidak ada `closed_set_missing.csv`.

## Cek klaim selisih rata-rata (dari file yang ada, 3 seed, rata-rata 5 kolom IN-C/A/R/Sketch/L)

| Klaim | Perhitungan | Hasil | Status |
|---|---|---|---|
| ViT-only +1.22 | F+K2 39.6455 − DOCO+P1 38.4289 | +1.2166 → +1.22 | cocok |
| Dual encoder +1.18 | PACE 52.6944 − **DOCO+DINOv2** 51.5132 | +1.1812 → +1.18 | cocok |

Catatan: +1.18 adalah selisih terhadap **DOCO+DINOv2**, bukan terhadap DOCO+P1. Terhadap DOCO+P1, PACE penuh
unggul +14.27. Bila naskah menulis "+1.18 vs DOCO+P1", kalimatnya perlu diperbaiki menjadi "vs DOCO+DINOv2"
(perbandingan encoder setara), seperti di deck slide 53.

Protokol closed-set yang sudah ada (untuk referensi): `research_integration/port_5080/PROTOCOL_CLOSED.md`,
`TABLES_PART3_5080.md` (IN-C 15 korupsi × 9.984; IN-A/R/Sketch 1 domain × 5.000; IN-L 6 × 4.992, seed 1–3).
