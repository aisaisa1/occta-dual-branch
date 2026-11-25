# Prompt Bagian 4 (RTX 5080): uji A2, persistensi optimizer vs learning rate (faktorial)

Spec: `research_integration/strong_method/PILOT_PACE_ABL.md` bagian A2 (dibekukan di commit 7c044fc, amandemen mesin ke
5080 dicatat di file yang sama sebelum ada run). Pertanyaannya: apakah keunggulan F (= PO_LR) datang dari optimizer
yang persisten, atau hanya dari learning rate yang lebih besar (x6.5)? Untuk menjawabnya, kedua optimizer diberi grid
lr dan anggaran pemilihan yang sama.

**Izin GPU:** prompt ini adalah izin GPU eksplisit, hanya untuk Bagian 4. Satu job GPU pada satu waktu. Sebelum mulai, cek
`nvidia-smi`. Kalau ada proses lain di GPU, jangan dimatikan: tunggu, lalu laporkan.

## Aturan tetap (sama seperti Bagian 1–3)
- Jangan ubah DOCO upstream atau file yang frozen/hash-pinned (run_sm8.py, octta_*.py, doco.py, file di FREEZE.json).
  Perilaku baru masuk lewat file harness baru. Satu-satunya perubahan pada file lama yang diizinkan: menambahkan
  `"run_lrf"` ke daftar `HARNESS` di `port_5080/run_sm_linux.py` (sama seperti waktu run_sm11 ditambahkan).
- Label hanya untuk evaluasi offline.
- Tidak ada unduhan tanpa izin. Kalau ada data atau cache yang belum ada, berhenti dan laporkan.
- SSD /mnt/data_recovery read-only: jangan di-remount, jangan ntfsfix, jangan ditulis.
- Jangan menghapus apa pun. Run yang gagal atau terblokir dipindah ke `runs/_blocked_rw`.
- Grid, gate, dan aturan keputusan di bawah dikunci sebelum ada run. Jangan diubah setelah melihat hasil. Kalau ada gate
  yang gagal, berhenti, tulis amandemen (apa yang terlihat, penyebab, perbaikan) **sebelum** run berikutnya, lalu laporkan.
- Angka 5080 tidak dicampur dengan angka 3060 dalam satu tabel.
- Commit ke branch setup-5080, tanpa file npz/pt. Semua file harus LF: cek `grep -c $'\r'` sebelum commit. Akhiri pesan
  commit dengan:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Desain (dari spec, tidak diubah)
- Faktor O ∈ {reset, persistent}:
  - reset = native DOCO: AdamW dibuat ulang setiap batch.
  - persistent = state AdamW (step, exp_avg, exp_avg_sq) dibawa lintas batch dan domain, seperti F.
- Faktor s ∈ {1, 2.5, 6.5, 13}: pengali lr untuk langkah refine. Bootstrap (belum ada adapted prompt) selalu memakai lr
  native.
- Nama arm (8 sel):

  | | s=1 | s=2.5 | s=6.5 | s=13 |
  |---|---|---|---|---|
  | reset | RS10 (≡ A0) | RS25 | RS65 | RS130 |
  | persistent | PS10 | PS25 | PS65 (≡ PO_LR) | PS130 |

  (PS10 ≡ arm PO di run_sm8.)
- Evaluasi F saja: ACC known, AUROC dari energi `lse(logits)`, H. Konfigurasi PACE juga dilaporkan:
  `(logsm K2(F) + logsm DINO)/2` dan `Z(lse K2(F)) + Z(lse DINO)`, persis seperti tables_part2.

## Tahap 0: persiapan (CPU)
1. `git fetch occta && git merge occta/main`.
2. Inventaris (hanya baca) untuk IN-C sev 5, ratio 0.50, 6 stream: run A0 seed 2–3, run PO_LR seed 1–3, cache P1
   (= A0 seed 1), dan logits DINOv2-L lc IN-C dari Bagian 2. Laporkan run mana yang sudah COMPLETE. Kalau ada yang
   kurang, berhenti.

## Tahap 1: harness baru dan gate parity
Buat `research_integration/strong_method/run_lrf.py` sebagai file baru, dengan pola run_sm11.py. Isinya:
- Import run_sm8, lalu tambah arm `RS25 RS65 RS130 PS10 PS25 PS130` beserta alias pengecekan `RS10` dan `PS65`. Untuk
  arm lain, delegasikan ke run_sm8 tanpa perubahan.
- **RSxx:** `model._build_prompt_optimizer = lambda: torch.optim.AdamW([model.model.prompts], lr=model.lr if
  model.adapted_prompt_stats is None else model.lr * s)`. Konstruktornya identik dengan
  `DOCO._build_prompt_optimizer`; hanya lr yang berubah. Tidak ada state yang dibawa.
- **PSxx:** sama dengan cabang PO_LR di `run_sm8.install`, tetapi `PO_LR_SCALE` diganti s. Pakai PersistentAdamW
  dari run_sm8 dengan build/harvest dan po_state.pt yang sama.
- Log per batch sama seperti run_sm8 (admitted, live/saved step norm, loss). Outputs: pred, negent, used, logits,
  labels.

Gate (Places365, seed 1):
- **Gate 1:** RS10 domain 0 bitwise identik dengan cache P1 (gate A0 run_sm8 pada setiap batch).
- **Gate 2:** PS65 domain 0 bitwise identik dengan run PO_LR seed 1 yang sudah ada (logits dan po_state.pt, sha256).
- **Gate 3:** setiap arm baru: batch 0 (bootstrap) identik dengan cache P1, karena bootstrap memakai lr native.

Kalau ada gate yang gagal: berhenti, tulis amandemen, laporkan. Run gate RS10/PS65 hanya untuk cek, lalu pindahkan ke
`runs/_gate_lrf` (jangan dihapus).

## Tahap 2: dev grid (GPU), Places365 seed 1, 15 domain kontinu
Buat `port_5080/lrf_chain.sh` sebagai file baru (LF). Polanya seperti sm11_screen.sh: resume-safe, menunggu GPU kosong,
log ke `logs/lrf_chain.txt`. Isinya berurutan:
`RS25 RS65 RS130 PS10 PS25 PS130` via
`VRDD_HARNESS=run_lrf bash research_integration/port_5080/run_stream_linux.sh places365 <arm> 1 main`.
Sel RS10 = cache P1 dan PS65 = PO_LR seed 1 diambil dari run yang sudah ada.

Pemilihan (CPU, `strong_method/lrf_select.py`, file baru):
- s*_reset = argmax_s mean H(F) atas 15 domain di antara {RS10, RS25, RS65, RS130}.
- s*_persistent = argmax_s yang sama di antara {PS10, PS25, PS65, PS130}.
- Kalau seri, pilih s yang lebih kecil.

Tulis `LRF_SELECT.json` (tabel 2×4: ACC/AUROC/H, plus s*) dan commit **sebelum** Tahap 3 dimulai. Laporkan juga
interaksinya, misalnya (PS65 − RS65) − (PS10 − RS10). Ini hanya deskriptif.

## Tahap 3: test (GPU)
- Stream: textures, inaturalist, sun, ssb_hard, ninco (Places365 tidak dipakai, karena itu dev). Seed 1–3.
- Sel: (reset, s*_reset) dan (persistent, s*_persistent).
- Run yang sudah ada dipakai ulang:
  - RS10 = A0: seed 1 dari cache P1, seed 2–3 dari run A0.
  - PS65 = PO_LR: seed 1–3.
  Yang dijalankan hanya sel yang belum ada, dengan tag main/seed2/seed3.
- Seed 2–3 untuk arm baru: inisialisasi dan daftar sampel sama dengan arm A0/PO_LR pada tag yang sama.
- **Gate 4:** batch 0 setiap run baru identik dengan batch 0 A0 pada seed yang sama.

Perkiraan biaya 5080: sekitar 2 menit per domain IN-C, yaitu sekitar 30 menit per arm per stream.
- Tahap 2: 6 arm, sekitar 3 jam.
- Tahap 3 paling lama: 2 sel × 5 stream × 3 seed = 30 arm-stream, sekitar 15 jam. Kalau s* jatuh ke RS10 dan/atau PS65,
  jumlahnya berkurang (0 run kalau keduanya jatuh ke situ).

Sebelum Tahap 3, laporkan estimasi jumlah run setelah s* diketahui.

## Tahap 4: tabel (CPU)
Buat `port_5080/tables_part4.py` sebagai file baru. Fungsinya diimpor dari tables_part2.py, yang tidak diubah. Output:
`TABLES_PART4_5080.md` dan `.json`.
- **Tabel dev:** grid 2×4 (ACC/AUROC/H dari F), s* yang dipilih.
- **Tabel test:** untuk F saja dan untuk konfigurasi PACE:
  - baris reset@s*_r, persistent@s*_p, ditambah referensi RS10 (DOCO) dan PS65 (F) kalau tersedia;
  - kolom ACC, AUROC, H per stream dan rata-rata.
- **Keputusan (unit = 5 stream × 15 domain = 75, rata-rata seed, untuk F saja):** "persistensi membantu di luar lr" jika
  `H(persistent, s*_p) − H(reset, s*_r) ≥ +0.50` dan menang ≥ 50/75. Kalau tidak, laporkan apa adanya: keunggulan F bisa
  dijelaskan oleh lr. Laporkan juga untuk konfigurasi PACE: mean, wins, Wilcoxon p.
- **Gate 5 (parity):** sel PS65 dan RS10 pada stream test harus reproduksi nilai F dan DOCO+P1 di TABLES_PART2_5080
  (max |selisih| = 0.0000).

## Laporan akhir
Formatnya seperti Bagian 2–3. Isinya:
- inventaris;
- Gate 1–5;
- LRF_SELECT.json (s*);
- tabel dev dan tabel test;
- verdict A2;
- waktu mulai/selesai GPU, puncak VRAM, dan amandemen (kalau ada).

File yang di-commit: run_lrf.py, lrf_chain.sh, lrf_select.py, tables_part4.py, md/json tabel, log chain, serta
metrics.json dan COMPLETE.json per run. Tanpa npz/pt. Push ke setup-5080, lalu berhenti. GPU dibiarkan kosong.
