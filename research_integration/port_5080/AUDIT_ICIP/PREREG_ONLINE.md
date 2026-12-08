# PREREG_ONLINE: PACE online vs replay, dan biaya online 4 konfigurasi

Ditulis 2026-12-08, sebelum menjalankan apa pun. **Status: DISETUJUI peneliti 2026-12-08 (ON-R / ON-N dan ambang §6); dieksekusi lewat PART11_5080_ONLINE_RATIO_SENS_PROMPT.md.** Belum ada kode online yang ditulis
atau dijalankan, dan belum ada GPU yang dipakai.

Konteks: AUDIT_ICIP.md (commit `04fb2d0`, `occta/setup-5080`). Di sana tercatat bahwa angka PACE dihitung lewat
replay CPU dari logit yang disimpan, dan bahwa waktu dan VRAM sistem gabungan adalah jumlahan komponen dari proses
terpisah.

## 0. Mesin dan izin

- **Harus RTX 5080.** Logit replay pembanding (`$VRDD_WORK_ROOT/DOCO_SM/runs/main/<stream>/PO_LR|A0/*/outputs.npz` dan
  cache DINOv2) serta angka naskah hanya ada di 5080. Hasil dari 3060 tidak bisa dibandingkan pada level 1e-5.
- Butuh izin GPU eksplisit di 5080: satu job GPU pada satu waktu, GPU idle (dicek dengan `nvidia-smi` sebelum tiap run).
- Kode metode dan baseline tidak diubah. File baru: `research_integration/port_5080/online/pace_online.py`.
  - Mengimpor harness beku `strong_method/run_sm8.py` (`run`, `install`, `PersistentAdamW`).
  - Mengimpor DINOv2 loader `dino_list_infer` / `PD.load_dinov2_lc_local`.
  - Mengimpor K2 / LOGP / RunningZ dari modul yang sama dengan `tables_part2.py`.
  - Tidak ada implementasi ulang.

## 1. Temuan sebelum rencana (fakta, dengan baris kode)

Fakta-fakta ini menentukan kriteria yang realistis:

1. **Logit ViT disimpan sebagai float16**: `run_sm8.py:378` `acc["logits"].append(logits.astype(np.float16))`.
2. **Logit DINOv2 disimpan sebagai float16**: `dino_list_infer.py:99`. Inferensinya memakai batch 128, sedangkan cabang
   ViT memakai batch 64. TF32 dimatikan (`:60`).
3. **Replay K2 bekerja pada logit fp16 itu.** Fitur direkonstruksi f = W⁺(z − b) dalam float64 (`tables_part2.py:86-106`).
4. Runtime harness memakai `cudnn.deterministic = True` dan `use_deterministic_algorithms(True)`
   (`geo_full_continual/run_geo.py:121-122`). Gate parity harness sudah membuktikan logit A0 bitwise sama dengan cache P1.

**Konsekuensi.** PACE online "asli" memakai logit dan fitur fp32, tanpa pembulatan fp16. Selisihnya terhadap replay
pasti berorde resolusi fp16 (~4e-3 sampai 8e-3 untuk logit berskala 8–15), bukan ≤ 1e-5. Jadi kriteria |Δ| ≤ 1e-5
**hanya bisa diuji** pada versi online yang meniru titik pembulatan replay. Karena itu rencana memisahkan dua mode
(§3), dan kriterianya perlu kamu putuskan (§6).

## 2. Data

- ImageNet-C severity 5, **stream Textures** (stream confirmatory, bukan stream dev Places365). Seed 1, 15 domain
  continual, protokol `frozen_config.yaml` (P1, batch 64, γ 6.5, ρ 0.9, RunningZ δ 0.99, LOGP α 0.5).
- Daftar sampel = daftar P1 cache yang sama. Gate: `sample_id_sha256` per domain sama dengan manifest.

## 3. Mode online

| Mode | Isi | Tujuan |
|---|---|---|
| **ON-R** (setara replay) | Satu proses: ViT+prompt (harness PO_LR) → logit dibulatkan ke fp16 → K2 float64 pada W⁺(z−b) → DINOv2 forward pada batch yang sama → logit dibulatkan ke fp16 → LOGP + RunningZ | Menguji bahwa pipeline online menghitung hal yang sama dengan replay (kriteria ketat) |
| **ON-N** (online asli) | Sama, tetapi tanpa pembulatan fp16. K2 pada fitur CLS fp32 dari hook input head, bukan rekonstruksi W⁺. | Mengukur dampak nyata replay terhadap metrik (deskriptif + ambang longgar) |

DINOv2 di kedua mode di-forward per batch 64, karena itu bentuk online yang sebenarnya. Ini satu-satunya sumber
selisih yang diketahui di ON-R (batch 64 vs 128 pada cuBLAS).

## 4. Gate (berhenti kalau gagal)

- **G0 parity ViT:** logit PO_LR ON-R domain 0 (setelah fp16) bitwise sama dengan `outputs.npz` replay. Kalau gagal,
  bandingan online vs replay tidak bermakna → STOP dan lapor.
- **G1 parity DINOv2:** logit DINOv2 batch 64 vs cache batch 128 pada domain 0. Dilaporkan max |Δ| fp32 dan jumlah elemen
  fp16 yang berbeda.
- **G2:** tidak ada NaN/Inf; jumlah sampel dan hash per domain cocok.

## 5. Metrik perbandingan (per domain dan rata-rata stream)

- max |Δ logit| ViT setelah K2, max |Δ logit| DINOv2, max |Δ skor deteksi S| (setelah RunningZ).
- Kesamaan argmax kelas fusi (% sampel).
- ΔACC, ΔAUROC, ΔH (pp), domain dan rata-rata.
- `online_vs_replay_per_domain.csv` berisi semua angka di atas per domain dan per mode.

## 6. Kriteria lulus (usulan; perlu persetujuanmu)

- **ON-R (kriteria dari prompt):** max |Δ| ≤ 1e-5 untuk logit ViT+K2 dan skor S, dan argmax fusi 100% sama, di semua
  15 domain.
  - **Pengecualian yang diusulkan:** logit DINOv2 boleh berbeda paling banyak 1 ulp fp16, akibat batch 64 vs 128
    (G1). Kalau perbedaan 1 ulp itu terjadi, lolos dinilai pada metrik (|ΔACC|, |ΔAUROC|, |ΔH| ≤ 0.01 pp) dan argmax
    ≥ 99.99%. Kalau kamu menolak pengecualian ini, ON-R pasti GAGAL setiap kali G1 menunjukkan ada elemen berbeda,
    dan hasilnya dilaporkan apa adanya.
- **ON-N (usulan baru):**
  - argmax fusi ≥ 99.9% sama;
  - |ΔACC|, |ΔAUROC|, |ΔH| rata-rata stream ≤ 0.05 pp;
  - tidak ada domain dengan |ΔH| > 0.15 pp.

  Kalau lolos, kalimat di naskah "angka replay = angka online" bisa dibela. Kalau gagal, naskah harus melaporkan angka
  online.
- Ambang tidak diubah setelah angka keluar.

## 6b. Aturan keputusan (ditambahkan peneliti 2026-12-08, sebelum run apa pun)

| Hasil | Keputusan |
|---|---|
| ON-R lulus + ON-N lulus | Angka naskah tetap (replay). Catat selisih maksimum ON-N (logit, skor S, argmax, ΔACC/ΔAUROC/ΔH) untuk satu kalimat di bagian metodologi. Lanjut ke Fig 2(b) dan sweep ρ/δ. |
| ON-R lulus + ON-N gagal | Laporkan angka online untuk semua baris Tabel II/III yang terdampak, yaitu setiap baris yang memakai replay K2 dan/atau fusi DINOv2. Di Part 11 hanya Textures seed 1 yang dijalankan online, jadi: tulis daftar baris terdampak, angka online yang sudah ada, dan perkiraan biaya GPU untuk run online lengkap, lalu **berhenti menunggu keputusan** sebelum run online tambahan. Fig 2(b) tetap dihitung, tetapi diberi label "replay, ON-N gagal" dan belum dipakai di naskah. Sweep ρ/δ tidak dijalankan. |
| ON-R gagal | **Berhenti.** Laporkan sumber selisih (ViT, K2, DINOv2, RunningZ, atau urutan batch), dengan domain dan batch pertama tempat selisih muncul. Bagian lain tidak dijalankan. |

Satu catatan, karena G0 dijalankan lebih dulu: kalau G0 gagal, keputusannya sama dengan "ON-R gagal".

## 7. Biaya online 4 konfigurasi

- **Konfigurasi:**
  - DOCO+P1 = harness A0;
  - PACE ViT-only = PO_LR + K2 online;
  - DOCO+DINOv2 = A0 + DINOv2 forward + LOGP/RunningZ;
  - PACE penuh = PO_LR + K2 + DINOv2 + fusi.

  Semua dalam satu proses per run, mode ON-N.
- **Domain:** Textures domain 01 (shot_noise), mulai dari boundary state domain 00 yang tersimpan (A0 untuk DOCO,
  PO_LR untuk PACE). Dengan begitu tidak ada bootstrap 50 langkah, dan beban per batch representatif.
- **Prosedur tiap run:** proses Python baru, lalu model dimuat, lalu `torch.cuda.synchronize()` dan
  `torch.cuda.reset_peak_memory_stats()`. Batch 0 sebagai warm-up tidak dihitung. Timer mulai setelah sinkronisasi
  pasca-batch 0, untuk batch 1–155. Di akhir: `synchronize()`, lalu baca `max_memory_reserved` dan
  `max_memory_allocated`.
- **Pengulangan:** 3 kali per konfigurasi, dengan urutan konfigurasi dirotasi antar ulangan (Latin square 4×4, 3 baris
  pertama), supaya efek panas GPU dan cache disk tidak berpihak.
- **Dilaporkan (mean ± std atas 3 ulangan):**
  - wall time per domain (termasuk loading, seperti harness);
  - waktu GPU (jumlah interval tersinkron forward + adaptasi + DINOv2 + K2/fusi per batch);
  - ms/citra;
  - peak reserved (GiB) dan peak allocated (GiB).
- **Keluaran:** `cost_online.csv` (satu baris per run, plus baris ringkasan).

## 8. Tensor yang tertumpuk (tugas 4)

- Dari Prompt 0 (AUDIT_ICIP §3c): tidak ditemukan tensor GPU yang tertumpuk. State tambahan F hanya `PersistentAdamW`,
  sekitar 0,1 MB. Logit harness dikumpulkan di CPU (`run_sm8.py:376-378`).
- Selama run biaya, `torch.cuda.memory_allocated()` dicatat setelah tiap batch. Pertumbuhan allocated dari batch 1 ke
  batch 155 > 64 MiB dianggap "tertumpuk", lalu dilaporkan beserta sumbernya. Sumber dicari dengan snapshot
  `torch.cuda.memory_snapshot()` hanya pada run tambahan, bukan run yang dihitung.
- **Tidak ada perbaikan tanpa izin.**

## 9. Perkiraan biaya GPU (5080, GPU idle)

- ON-R + ON-N: 2 × 15 domain × sekitar 170 s ≈ 85 menit.
- Biaya: 12 run × 1 domain × 2–3 menit ≈ 35 menit.
- Total sekitar 2 jam.

## 10. Keluaran

- `ONLINE_CHECK.md`: gate, tabel perbandingan, verdict per mode, tabel biaya, temuan tensor.
- `cost_online.csv`.
- `online_vs_replay_per_domain.csv`.
- Semua di `research_integration/port_5080/PACE_FINAL/13_online/` pada branch setup-5080 (commit LF, tanpa npz).
