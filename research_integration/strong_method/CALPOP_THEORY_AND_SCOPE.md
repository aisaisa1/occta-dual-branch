# Kalibrasi PACE: dasar teoretis dan rencana varian composition-balanced
Dibuat: 2026-12-04. Status: pilot CALPOP sedang berjalan (3060). Skrip awal: `pace_calib_population_replay.py` (chat); versi repo: `research_integration/strong_method/diag/calpop.py`, spesifikasi `PILOT_CALPOP.md`, commit bddf7d7.

## Koreksi klaim paper
- Klaim "kalibrasi menurunkan H pada proporsi unknown rendah" di draf paper (abstrak, Subbab kalibrasi, kesimpulan, kontribusi 2) berasal dari replay RTX 3060 dengan trajektori tetap. Data 5080 (`part7-unknown-ratio-5080.md`): K2 seluruh batch − F positif pada r 10–90% (ViT-only, seed 1). Klaim harus diganti sebelum submisi.
- Persistensi optimizer tidak signifikan (ΔH 0,16, CI [−0,18; 0,50]). Persamaan γ diturunkan menjadi detail implementasi.

## Dasar teoretis (identitas aljabar, per dimensi)
Untuk populasi P dengan proporsi known π_P:
- m_P = π_P m_K + (1 − π_P) m_U
- s_P² = π_P s_K² + (1 − π_P) s_U² + π_P(1 − π_P)(m_K − m_U)²
Selisih lokasi dua populasi: m_A − m_B = (π_A − π_B)(m_K − m_U).

Prediksi yang konsisten dengan data:
- true-known (π=1), routed-known, seluruh batch, true-unknown (π=0) terurut sepanjang garis interpolasi lokasi; AUROC yang diamati mengikuti urutan itu.
- Subset acak ≈ seluruh batch karena π sama: komposisi, bukan jumlah sampel.
- Keunggulan seluruh batch atas routed-known sebanding dengan selisih π antara R dan B. Saat presisi routing turun (r 0,90: 17%), π_R ≈ π_B, keunggulan mengecil (+0,07, tidak signifikan). Cocok dengan Part 7.
- Batasan: hanya suku lokasi yang monoton; suku skala punya π(1 − π).

## Hipotesis mekanisme (belum diuji)
Kalibrasi memetakan pusat populasi estimasi ke μ_S. W μ_S + b diduga berlogit datar (skor ID rendah). Statistik yang condong ke unknown mendorong unknown ke daerah ini. Uji: score probe (skor di μ_S vs skor known/OOD).

## Varian composition-balanced
EMA terpisah untuk R dan U, digabung dengan λ tetap:
- μ̃ = λ μ̂_R + (1 − λ) μ̂_U
- s̃² = λ ŝ_R² + (1 − λ) ŝ_U² + λ(1 − λ)(μ̂_R − μ̂_U)²
Motivasi: operator tidak bergantung pada komposisi batch; λ < π_B menggeser statistik ke arah unknown (arah oracle terbaik). λ = 0 = rejected-only.
Risiko: U kecil saat r rendah (noisy); closed-set U berisi known terdistorsi; kontaminasi routing.

## Pilot CALPOP (aturan dikunci di bddf7d7, sebelum angka)
- Data: logit run F (PO_LR), RTX 3060, IN-C sev 5, seed 1–3, r 0,10–0,90. Fitur direkonstruksi dari logit lewat head terbalik (sama dengan replay K2 sebelumnya). Routed = mask `used`. eps 1e-6.
- Lengan baru: balanced λ ∈ {0; 0,25; 0,5; 0,75}, oracle seluruh true-unknown, score probe. Lengan lama (K-all, K-rk, K-ru, K-orc) wajib reproduksi ≤ 1e-6.
- Aturan utama λ = 0,5 lulus jika ketiganya terpenuhi: r 0,10 ΔH vs K2 ≥ +0,30 dan menang ≥ 60/90; r 0,50 kalah ≤ 0,10 H; r 0,90 kalah ≤ 0,10 H. λ lain deskriptif.
- Kriteria usulan di bagian Eksperimen bawah TIDAK dipakai untuk pilot ini; yang berlaku aturan di atas.

Catatan cakupan (ditulis sebelum hasil, 2026-12-04 ~16:00 WIB):
1. Premis "K2 gagal di r 0,10" hanya berlaku pada replay 3060. Di 5080 K2 positif pada r 0,10 (+0,74 [0,61; 0,85]). Hasil pilot, lulus atau gagal, berlaku untuk replay 3060 saja; klaim paper (5080) butuh replikasi terpisah.
2. Prediksi teori untuk λ = 0,5: di r 0,10, π_B ≈ 0,9 sehingga λ = 0,5 menggeser statistik ke arah unknown (diharapkan membantu deteksi). Di r 0,90, π_B ≈ 0,1 sehingga λ = 0,5 justru menggeser ke arah known (diharapkan merugikan). Kegagalan di r 0,90 tidak membantah teori.
3. Pilot tidak mencakup closed-set. Jika lulus, ACC closed-set harus dicek sebelum dijadikan komponen.

## Eksperimen (rencana awal)
| Uji | Konfigurasi |
|---|---|
| Populasi | none, full, routed, rejected, balanced λ ∈ {0; 0,25; 0,5; 0,75}, oracle known/unknown |
| Proporsi | r 0,10 sampai 0,90 (sama dengan Part 7) |
| Closed-set | ImageNet-C tanpa OOD, wajib dicek untuk balanced |
| Mekanisme | skor di μ_S vs known/OOD |
| Pelaporan | ACC, AUROC, H; rata-rata ± std, 3 seed; CI berpasangan per stream |
