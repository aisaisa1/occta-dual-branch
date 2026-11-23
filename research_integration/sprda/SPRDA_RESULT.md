# SPRDA — hasil pilot dev dan keputusan (2026-11-23)

Protokol: `PROTOCOL_SPRDA_PILOT.md` (dibekukan di commit 3ec1993 sebelum ada angka). Rumus dan diagram ada di sana (§2).
Data: replay CPU atas output PO_LR 3060, Places365-C dan SSB-Hard (dev), seed 1–3, 15 domain. Tidak ada stream held-out,
tidak ada GPU, tidak ada sweep.

## Reproduksi
```
python -B -m research_integration.sprda.unit_test                      # 9/9 PASS
PYTHONIOENCODING=utf-8 python -B -m research_integration.sprda.pilot > research_integration/sprda/PILOT_REPORT.md
```
(python = reproduction_setup/.runtime/mamba/envs/doco/python.exe; butuh E:/DOCO_SM/runs dan E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN.)
File: `sprda.py` (inti), `unit_test.py`, `pilot.py`, `PILOT_REPORT.md`, `PILOT_RESULT.json` (per domain), `PILOT_VERDICT.json`.

## Readiness (unit test, CPU)
| Cek | Status |
|---|---|
| Parity zero-init dengan B0 (W_up = 0) | PASS |
| Gradien hanya di adapter; f_0 tanpa gradien; step 1 grad W_down = 0 (sesuai), step 2 > 0 | PASS |
| State Adam persisten antar-batch dan domain | PASS |
| Urutan pra/pasca-update: skor batch t memakai θ_{t−1} | PASS |
| Jalur klasifikasi tidak berubah (ACC identik semua arm) | PASS (juga terlihat di pilot) |
| Bobot B3 kausal, rata-rata 1; B3P permutasi dari B3 | PASS |
| K2 identik dengan versi tabel (final_tables_k2) | PASS |
| Label target / domain masa depan di adaptasi | tidak ada (label hanya untuk evaluasi setelah skor) |

## Tabel kontrol (rata-rata 3 seed)

| Arm | Places ACC | Places AUROC | Places H | ΔH (per seed) | SSB-Hard H | ΔH (per seed) |
|---|---|---|---|---|---|---|
| B0 = F+K2 | 66,81 | 82,53 | 73,73 | — | 67,60 | — |
| B1 momen ALL | 66,81 | 83,47 | 74,11 | +0,38 (+0,47 +0,33 +0,35) | 67,78 | +0,17 (+0,25 −0,20 +0,47) |
| B2 + preservasi cosine | 66,81 | 83,50 | 74,12 | +0,39 | 67,77 | +0,17 |
| B3 + bobot residual | 66,81 | 83,51 | 74,12 | +0,40 (+0,48 +0,35 +0,37) | 67,77 | +0,17 (+0,18 −0,18 +0,50) |
| B3P bobot dipermutasi | 66,81 | 83,50 | 74,12 | +0,39 | 67,83 | +0,23 |
| ref: cabang ALL + K2 (2× compute) | 66,81 | 86,52 | 75,28 | +1,55 | 66,97 | −0,63 |

Waktu adapter (CPU, skor + update): 3,3–4,1 ms/batch vs DOCO 1.712 ms/batch di GPU 3060 → overhead < 0,3%.

## Keputusan pra-registrasi: **NO-GO**
- G1 gagal: ΔH Places +0,38 s.d. +0,40, jauh di bawah +1,0.
- G2, G3, G4 lolos (ACC identik; SSB-Hard tidak turun; overhead dapat diabaikan).
- G5 gagal: B3 − maks(B1, B2, B3P) = +0,00 di Places, dan B3P lebih tinggi dari B3 di SSB-Hard. **Tidak ada bukti**
  bahwa bobot residual atau preservasi semantik berpengaruh: keempat arm adapter praktis identik (selisih ≤ 0,02 H).

## Apa yang sebenarnya dipelajari adapter
- Koreksinya sangat kecil: rasio norma f_d/f_0 0,996 (known) vs 0,988 (unknown), cos(f_d, f_0) ≥ 0,993.
  Arah penekanan norma unknown benar, tetapi besarnya jauh dari cabang ALL (rasio unknown/known ≈ 0,63–0,75, d29).
- Koreksi adapter hampir **ortogonal** terhadap koreksi cabang ALL: cos(Δ, Δ_ALL) = +0,05 (Places), +0,02 (SSB-Hard).
  Adapter tidak mereproduksi apa yang dipelajari cabang ALL.
- Adapter bukan sekadar re-alignment momen closed-form: R1 (re-alignment per batch) justru menurunkan AUROC (81,66 vs
  82,53), sedangkan adapter menaikkan (83,5). Tetapi gain-nya kecil dan identik untuk semua bentuk loss, jadi yang bekerja
  adalah komponen pencocokan momen bersama, bukan preservasi atau pembobotan.
- Penjelasan yang konsisten dengan d30: perubahan norma cabang ALL tidak dapat diprediksi dari fitur FILTERED (K5 tidak
  transfer, R² rendah). Cabang ALL melihat citra lewat prompt lain di dalam jaringan; adapter yang hanya membaca f_c tidak
  punya akses ke informasi itu. Keterbatasan ini struktural, bukan semata hyperparameter.
- Catatan jujur: konfigurasi tetap (rank 16, lr 1e-3, 1 langkah/batch) belum menguji apakah adapter berkapasitas atau
  laju belajar lebih besar mengubah hasil. Sesuai instruksi tidak ada sweep; argumen struktural di atas membuat kenaikan
  besar tidak mungkin tanpa informasi baru, tetapi itu belum dibuktikan secara eksperimen.

## Audit novelty (tanpa penelusuran sistematis baru; perlu verifikasi sebelum dikutip)
| Komponen SPRDA | Kerja terdekat | Overlap |
|---|---|---|
| Pencocokan momen batch ke statistik source (B1) | DOCO (loss statistik prompt) | Langsung: loss yang sama, hanya pada adapter |
| Adapter residual low-rank untuk CTTA | ViDA (adapter rank tinggi/rendah, ICLR 2024), EcoTTA (meta-network ringan, CVPR 2023) | Tinggi untuk bentuk adapter |
| Preservasi semantik terhadap referensi beku (B2) | Self-distillation/regularisasi ke model asli (EcoTTA, CoTTA) | Tinggi |
| Pemisahan objektif ID vs OOD, penekanan norma OOD | ROSETTA (arXiv 2604.01589) | Tinggi untuk motivasi |
| Bobot dimensi dari mismatch momen residual (B3) | Belum ditemukan padanan langsung (belum dicari sistematis) | Hipotesis novelty; **tidak terbukti berguna** (G5 gagal) |

Kontribusi yang terbukti dari pilot ini: tidak ada yang melampaui F+K2 secara berarti. Kontribusi yang tersisa hanyalah
hasil negatif yang informatif: detektor ringan di atas fitur FILTERED tidak dapat menggantikan cabang ALL, karena
informasi deteksi cabang ALL berasal dari adaptasi di dalam jaringan.
