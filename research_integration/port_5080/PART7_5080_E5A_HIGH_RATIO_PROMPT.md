# Prompt Bagian 7 (RTX 5080): E5A unknown ratio r = 0.75 dan 0.90 (melengkapi Tabel Sensitivity to Unknown Proportion)

Tujuan: menambah dua kolom r = 0.75 dan r = 0.90 ke tabel E5A (`05_unknown_ratio/e5a_summary.csv`). Kolom yang sudah ada:
r = 0 / 0.10 / 0.25 / 0.50, ImageNet-C, seed 1, 6 stream OOD x 15 domain. Sistem yang dihitung tetap sama: DOCO (A0 = cache
DOCO+P1), F (PO_LR), F+K2 all-target, dan F+K2 routed-known. Tanpa DINOv2, sama dengan r <= 0.5.

**Izin GPU:** prompt ini adalah izin GPU eksplisit untuk Bagian 7 saja.
- Dari pihak kita hanya boleh ada satu job GPU pada satu waktu.
- Antrekan Bagian 7 di belakang job kita yang masih berjalan, misalnya Bagian 6. Jangan menjalankannya paralel dengan job kita.
- Job user lain tidak boleh diganggu. Berbagi GPU hanya boleh kalau total VRAM < 14 GiB, sama dengan `wait_gpu` di
  `pace_tier2.sh`.

**Lanjut otomatis:** setelah setiap laporan stage, langsung lanjut. Berhenti hanya untuk HARD FAIL, BLOCKED (hanya
rasio/stream terkait), atau keputusan di luar prompt ini.

## 0. Amandemen yang ditulis SEBELUM run (commit dulu, baru GPU)
`frozen_config.yaml` sudah mengunci definisi rasio > 0.5 (`E5.rule_gt_0_5`). Run untuk r = 0.75/0.90 hanya dikeluarkan
oleh `budget.E5A`. Tambahkan blok berikut di bawah `budget:` tanpa mengubah baris lama, lalu commit sebelum job GPU pertama:

```yaml
  E5A_amendment_A7: "researcher decision 2026-11-29, after tier 2 was reported, before any r>0.5 list or run exists:
    run r 0.75 and 0.90 (seed 1, 6 IN-C streams, arms A0 and PO_LR, no DINO) under the locked E5.rule_gt_0_5;
    label exploratory + non-native; no confirmatory claim; r <= 0.5 rows unchanged"
```

## 1. Definisi daftar sampel (mengikuti `E5.rule_gt_0_5`)
- unknown = min(5000, citra unik yang tersedia); known = unknown x (1 - r) / r, tanpa replacement.
  - r = 0.75: NUM_OOD = 5000, NUM_EX = 1666, N = 6666, drop_last → 104 batch.
  - r = 0.90: NUM_OOD = 5000, NUM_EX = 555, N = 5555, drop_last → 86 batch.
  - Ini cerminan r = 0.25 dan r = 0.10 dengan peran known dan unknown ditukar.
- Mekanisme campuran tetap native (`octta_data._load_with_ood`), hanya parameternya yang berbeda:
  - ID = NUM_EX citra pertama dari daftar ID robustbench yang terurut. Ini prefix dari himpunan ID r = 0.5.
  - OOD = `indices[:5000]` dari `RandomState(1).shuffle`, sama dengan himpunan OOD r = 0.5.
  - Loader = shuffle dengan `torch.Generator(1)`, batch 64, drop_last.
- Audit ketersediaan dulu: untuk tiap stream dan domain, catat `n_ood_folder`.
  - Kalau ada sumber dengan < 5000 citra unik, pakai unknown = tersedia dan known = unknown x (1 - r) / r, lalu catat N
    aktual. Jangan isi kekurangannya dengan citra berulang.
  - Diperkirakan semua sumber cukup, karena r = 0.5 sudah memakai 5000 OOD per domain.
- Label kolom di semua output: `non-native (known reduced, unknown fixed 5000)`.

## 2. Kode (file baru atau perluasan; jangan ubah file upstream DOCO)
- `pace_final/e5_lists.py`:
  - Tambah `r075` dan `r090` ke `RATIOS`, dengan NUM_ID/NUM_OOD per rasio mengikuti bagian 1. Jangan lagi memakai
    `NUM_ID 5000` yang tetap untuk semua rasio.
  - Gate G1–G4 tetap berlaku, ditambah G5: setiap path ID r > 0.5 adalah prefix dari daftar ID r = 0.5, dan himpunan OOD-nya
    sama persis dengan r = 0.5.
  - Simpan `known_kept`, `unknown_kept`, dan `actual_unknown_fraction` ke `LISTS_MANIFEST.json`.
- `pace_final/build_p1_e5.py` dan `pace_final/run_sm_e5.py`:
  - Tambah pilihan `--ratio r075|r090`.
  - Runtime patch: NUM_EX dan NUM_OOD per rasio (1666/5000 dan 555/5000), juga jumlah sampel dan batch.
- `pace_tier2.sh`: jangan diubah. Buat `pace_e5_high.sh` hasil salinan logika `run_exp`/`gate0`/`wait_gpu` untuk
  `r075 r090` saja, dengan work root `05_unknown_ratio/{P1,work}_{r075,r090}`.
- `pace_final/tier2_eval.py`:
  - Tambahkan r 0.75/0.90 ke loop `e5a()` dan ke daftar ratio summary.
  - Baris r 0/0.10/0.25/0.50 harus bit-identik dengan `e5a_summary.csv` sekarang. Cek dengan diff sebelum commit.

## 3. Gate sebelum dan sesudah GPU
- **CPU smoke:**
  - Bangun daftar untuk 1 stream (places365) dan cek G1–G5.
  - Hitung known/unknown setelah drop_last. Harapannya r075 1664 + 4992 (104 batch) dan r090 552 + 4952 (86 batch);
    catat angka sebenarnya.
- **GPU smoke** (places365, domain 0, kedua rasio):
  - P1 build COMPLETE.
  - Batch 0 PO_LR (logits dan routing) sama bitwise dengan cache P1 baru (`gate0`).
- **Per stream:** 15/15 domain COMPLETE dan gate0 PASS. Kalau gagal, stream itu BLOCKED; lanjut ke stream atau rasio
  berikutnya.
- **Disk:** sebelum mulai, free disk harus >= 1,5 x kebutuhan. Perkirakan dari ukuran `work_r025` + `P1_r025` untuk r075
  dan `work_r010` + `P1_r010` untuk r090.

## 4. Evaluasi dan output
- Perbarui `05_unknown_ratio/e5a_per_domain.csv` dan `e5a_summary.csv`. Kolom dan kontrasnya sama dengan sekarang:
  - kontras: all-target − routed-known, all-target − F, F − DOCO, all-target − DOCO;
  - metrik: ACC, AUROC, H;
  - CI: bootstrap klaster stream, B = 10000.
- Isi kolom `note` untuk r > 0.5 dengan "exploratory, seed 1, non-native (known reduced), cluster = stream (6)".
- Tambahan deskriptif (hanya r > 0.5): untuk F+K2 routed-known, laporkan `k2_n_eff` dan berapa batch yang fallback.
  - Pada r = 0.9 hanya sekitar 6 known per batch, jadi routed-known bisa sering fallback.
  - Ini temuan yang harus ditulis, bukan bug.
- `TIER2_REPORT.md`: tambah subbagian "E5A r 0.75 / 0.90 (amendment A7)" yang berisi:
  - tabel seperti r <= 0.5;
  - N aktual per rasio;
  - kalimat bahwa ACC pada r > 0.5 dihitung atas 1664/552 known per domain. Himpunan known-nya adalah subset dari r <= 0.5,
    jadi ACC lintas sisi r = 0.5 tidak sepenuhnya sebanding; AUROC dan H lebih sebanding.
- Figure F6: tambah titik r = 0.75/0.90 dan tandai sisi non-native, misalnya dengan marker kosong.
- Jangan ubah angka atau label pada T1–T6 yang lain.

## 5. Laporan akhir (tempel ke chat)
- Satu tabel per rasio r = 0, 0.10, 0.25, 0.50, 0.75, 0.90 dengan kolom ACC / AUROC / H untuk keempat sistem.
- ΔH dan CI untuk all-target − F dan all-target − routed-known di setiap r.
- N aktual per rasio, status gate per stream, dan jam mulai/selesai GPU.
- Status setiap rasio: COMPLETE atau BLOCKED (dengan alasannya).
- Jangan menafsirkan hasil melebihi label eksploratif seed 1.

## 6. Aturan tetap
- Label hanya untuk evaluasi; routed-known memakai routing DOCO, bukan label.
- Tidak ada unduhan. Tidak ada penghapusan; run yang gagal dipindah ke `failures/`. SSD /mnt/data_recovery read-only.
- Angka 5080 tidak dicampur dengan angka 3060.
- Commit ke setup-5080 tanpa npz/pt. Semua file teks harus LF; cek dengan `grep -c $'\r'` sebelum push.
- Akhiri pesan commit dengan:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Perkiraan waktu: tier 2 butuh sekitar 11 jam untuk 3 eksperimen x 6 stream (r010, r025, E10). r075 setara r025 dan r090
  setara r010, jadi perkirakan sekitar 7 jam GPU idle.
