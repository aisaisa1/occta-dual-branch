# PREREG PART 27: diagnostik kontribusi prompt dan kolaps/drift token

Ditulis 19 Des 2026, branch `part27-prompt-diag`, sebelum metrik arm PART 27 atau metrik token dihitung.
Kode: `part27_diag.py` (di-commit bersama berkas ini). Perubahan setelah angka terlihat = amandemen `A27-x` bertanggal di akhir berkas.

## 0. Yang sudah terlihat sebelum commit ini
- Angka B3 (= A0 PART 25) di dev, test, dan int 1, dari PART 25. ACC Source-only satu domain juga terlihat saat membuka manifest (places365 gaussian_noise 56,0; places365 mosaic 1,8).
- Norma prompt satu run (textures s1, cabang A): 54,4 setelah batch 0 dan 55,1 setelah batch 1, sedangkan ‖P_0‖ ≈ 2,83–2,85. Jadi **hasil C2 hampir pasti sudah bisa ditebak** (drift ≥ 18 pada run itu) dan C2 bukan uji buta. Ambang tidak diubah.
- Kosinus antar token dan rank efektif belum pernah dihitung.

## 1. Spesifikasi (disalin verbatim)

D1. Dekomposisi gain: prompt vs kalibrasi

Desain faktorial 2 × 2 (prompt × kalibrasi), DINOv2 fusion menyala di semua sel kecuali disebut lain. Prompt berlaku untuk cabang V dan A.

Arm	Prompt V	Prompt A	Kalibrasi (K2 diag dan FCS, reference seperti TRIADE sekarang)
B0	beku	beku	tidak
B1	beku	beku	ya
B2	adaptif	adaptif	tidak
B3	adaptif	adaptif	ya (= TRIADE-FCS saat ini, harus mereproduksi A0 PART 25)
B4	adaptif	beku	ya
B5	beku	adaptif	ya

Sekunder (kalau artefak ada): B1 dan B3 tanpa DINOv2; run tanpa prompt sama sekali di tempat B0/B1.

Gate R0: B3 harus mereproduksi angka TRIADE-FCS yang tercatat, |ΔH| ≤ 0.10 dan |ΔAUROC| ≤ 0.10. Kalau gagal, berhenti dan laporkan.

Besaran yang dilaporkan (per benchmark, near/far terpisah, untuk ACC, AUROC, H):

Efek prompt dengan kalibrasi: P = B3 − B1.
Efek kalibrasi dengan prompt adaptif: K = B3 − B2.
Interaksi: I = (B3 − B2) − (B1 − B0).
Total atas B0: T = B3 − B0.
Bagian prompt: s_P = P / T (laporkan juga dengan CI; kalau T ≤ 0.5 H, tulis "tidak terdefinisi").
Per cabang: B4 − B1 (sumbangan prompt V, harus terlihat di ACC) dan B5 − B1 (sumbangan prompt A, harus terlihat di AUROC).
D2. Kolaps dan drift token prompt

Untuk setiap snapshot t, cabang (V, A), lapisan yang di-prompt, benchmark, seed. Notasi: P_t ∈ R^{8×768}, baris p_{t,i}.

Kosinus berpasangan rata-rata: c̄_t = rata-rata cos(p_{t,i}, p_{t,j}) untuk i < j.
Rank efektif: exp(entropi Shannon dari σ²/Σσ²) dari singular value P_t (rentang 1 sampai 8).
Norma per token: ‖p_{t,i}‖, min/median/maks.
Drift dari inisialisasi: ‖P_t − P_0‖_F / ‖P_0‖_F, dan cos rata-rata tiap token ke versinya di t = 0.
Drift per domain: nilai di batas tiap domain korupsi.

Laporkan kurva sepanjang stream (median dan rentang antar seed) dan nilai akhir. Deskriptif: korelasi Spearman antara c̄_t (atau rank efektif) per segmen dan H/AUROC per segmen, tanpa klaim kausal.

Mode terbatas (kalau hanya prompt akhir tersimpan): hitung metrik di atas untuk P_akhir vs P_0 saja, beri label final-only, dan tulis di SUMMARY bahwa dinamika tidak teramati.

Aturan keputusan (dibekukan sebelum angka)
ID	Aturan	Arti
K1	s_P pada H < 0.25 di kedua benchmark (test)	Prompt menyumbang kecil. Perbaikan prompt ditunda; prioritas tetap PART 25 dan generalitas.
K2	s_P pada H ≥ 0.50 di kedua benchmark	Prompt penting. Perbaikan prompt layak dikejar (D2 menentukan arahnya).
K3	Di antara K1 dan K2, atau berbeda antar benchmark	Laporkan apa adanya; keputusan dibahas dengan Aisya.
K4	B5 − B1 pada AUROC < 0 dengan CI atas < 0	Adaptasi prompt A merusak deteksi. Bukti langsung untuk anchor objective PART 23.
C1	Kolaps: c̄ akhir > 0.90 atau rank efektif akhir < 2, pada ≥ 50% unit (stream × seed), untuk salah satu cabang	Loss diversity masuk antrean GPU sebagai kandidat.
C2	Drift: ‖P_akhir − P_0‖_F / ‖P_0‖_F > 1 pada ≥ 50% unit	Catat sebagai risiko forgetting untuk PART 26.

Statistik: cluster bootstrap dengan unit stream × seed, B = 10000, interval percentile 95%. Agregasi macro antar stream, mean ± std antar seed. Tanpa koreksi Holm (diagnostik), tetapi tulis jumlah perbandingan.

## 2. Operasionalisasi (dibekukan)
- **D1 primer BLOCKED.** Tidak ada logit prompt beku (G0). B0, B1, B4, B5 tidak dihitung; P, I, T, s_P, dan K1 sampai K4 berstatus BLOCKED. Yang bisa dihitung: B2, B3, dan K = B3 − B2.
- **Sekunder (tanpa prompt sama sekali).** S0, S1 = ViT murni di tempat B0, B1; S4, S5 = ViT murni di tempat prompt beku pada B4, B5. Hanya IN-C dan LAION-C int 3. P', I', T', s_P' dihitung dengan rumus yang sama dan diberi tanda aksen.
  - P' = efek token prompt **dan** adaptasinya terhadap tanpa token. Ini bukan P.
  - Hasil sekunder **tidak** mengubah status K1 sampai K4.
- Tanpa DINOv2: B2, B3, S0, S1. Kelas = argmax cabang V; skor = skor cabang A tanpa fusi.
- Tanpa kalibrasi: kelas = argmax ½(logsm V mentah + logsm D); skor = Z(lse A mentah) + Z(lse D).
- V = `PO_LR_MLL2`, A = `PO_LR_ALL` (lihat G0 butir 2).
- **Split.** Dev = IN-C Places365 s1. Test = IN-C 5 stream × s1–3 (15 unit) dan LAION-C int 3 6 stream × s1–3 (18 unit). LAION-C int 1 = held-out, deskriptif. IN-C Places365 s2–3 tidak dipakai. Near = ssb_hard, ninco.
- **Bootstrap.** Unit = stream × seed; klaster = stream (3 seed satu stream tidak independen; sama dengan PART 25). B = 10000, seed 0, persentil 95%. CI s_P memakai resample yang sama untuk pembilang dan penyebut. Bila T ≤ 0,5 H → "tidak terdefinisi"; proporsi resample dengan T ≤ 0,5 ikut dilaporkan. s_P hanya untuk H. IN-C hanya punya 5 klaster dan LAION-C 6, jadi CI bersifat indikatif.
- **D2.** Prompt primer = `saved` (keadaan yang dipakai batch berikutnya); `live` dilaporkan juga. t = 0 adalah P_0, t = 1..D adalah akhir domain. P_akhir = akhir domain terakhir.
  - C1 dan C2 dievaluasi per cabang pada 33 unit test; PASS bila terpenuhi untuk salah satu cabang. Dev dan int 1 terpisah.
  - Dua syarat C1 (c̄ > 0,90; rank < 2) dihitung per unit dengan "atau".
  - Norma Frobenius per batch dari `batches.csv` dipakai untuk melihat bagian drift yang sudah terjadi di batch 0 (batas bawah drift: | ‖P_t‖ − ‖P_0‖ | / ‖P_0‖). Deskriptif.
- **Spearman.** Per unit test, antar domain: c̄ dan rank efektif cabang V terhadap H; cabang A terhadap AUROC dan H. Dilaporkan median dan rentang antar unit. Urutan domain = tingkat kesulitan korupsi, jadi korelasi ini terkontaminasi dan tidak dibaca kausal.
- **R0.** Per unit, terhadap A0 PART 25.
- Satu proses, `nice -n 19`, 2 thread, tanpa GPU. Load dicek sebelum tiap unit.

## Amandemen
**A27-1 (19 Des 2026).** Versi lengkap prompt PART 27 diterima setelah commit `8bda436`. Isi §D1, §D2, dan aturan keputusan sama. Satu syarat baru: PART 27 tidak dijalankan bersamaan dengan PART 25.
- Yang sudah terjadi: D2 selesai dan D1 sempat berjalan sekitar 11 menit bersamaan dengan sweep rasio PART 25. Keduanya CPU dan deterministik, jadi angkanya tidak terpengaruh; hanya waktu jalannya.
- Tindakan: proses D1 dijeda (SIGSTOP) dan dilanjutkan otomatis setelah sweep PART 25 selesai. Tidak ada definisi, ambang, atau arm yang berubah.
- Angka yang sudah terlihat saat amandemen ditulis: semua metrik D2. Belum ada angka arm D1.

**A27-2 (19 Des 2026).** Aisya menyetujui 36 run inferensi GPU dengan prompt beku (IN-C dan LAION-C int 3, 6 stream × seed 1–3). D1 primer dibuka untuk dua benchmark itu; LAION-C int 1 tetap BLOCKED.
- Run: `frozen_open.py`. Prompt = P_0(seed), tidak pernah di-update, mode eval, fp32; logit disimpan fp16 seperti run adaptif. Satu pass dipakai untuk V dan A.
- Gate kesetaraan per domain (batch pertama): ViT yang sama tanpa token harus memberi logit Source-only yang tersimpan, selisih maksimum ≤ 0,05. ID sampel dan label harus sama dengan P1. Kalau gagal, berhenti.
- B0, B1, B4, B5, P, I, T, s_P, K1–K4 dihitung persis menurut §1. Sekunder S0–S5 tetap dilaporkan dengan tanda aksen.
- Pembacaan yang dibekukan: K1 dan K2 memakai titik estimasi s_P (H, semua stream test). Kalau s_P tidak terdefinisi di salah satu benchmark, statusnya K3. K4 dinilai per benchmark; PASS = terpenuhi di keduanya, MIXED = di satu saja.
- Jadwal: sweep PART 25 dijeda selama run GPU, lalu dilanjutkan; D1 berjalan setelah sweep selesai. Proses D1 lama (belum menghasilkan satu unit pun) dihentikan dan diganti versi ini.
- Angka yang sudah terlihat: metrik D2 saja. Belum ada angka arm D1.
