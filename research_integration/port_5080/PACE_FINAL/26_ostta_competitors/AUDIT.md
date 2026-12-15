# X12 langkah 1: audit kode resmi pesaing OSTTA (CPU, 2026-12-13)

Diperiksa dengan `git clone --depth 1` dan GitHub API, tanpa menjalankan kode apa pun.

| metode | URL di prompt | status | commit / tanggal | isi repo |
|---|---|---|---|---|
| LU-OSTTA (Rafi dkk., WACV 2026) | https://github.com/takihasan/LU-OSTTA | repo ada, **kode belum dirilis** | `7277164` (HEAD main, "Update README.md"; repo diperbarui 2026-10-22) | hanya `README.md`: "We will release the code soon." |
| PAF-KIP (Lee dkk., BMVC 2025) | https://github.com/powerpowe/PAF-KIP-OSTTA | **404** (repo tidak ada) | – | – |
| PAF-KIP, repo penulis dengan judul makalah yang sama | https://github.com/powerpowe/Stabilizing-OSTTA | repo ada, **kode belum dirilis** | `270c3d1` (2025-12-04) | hanya `README.md`: "Code will be available soon." |

## Butir audit yang diminta

| butir | LU-OSTTA | PAF-KIP |
|---|---|---|
| backbone / dataset / konfigurasi yang didukung | tidak dapat diaudit (tidak ada kode) | tidak dapat diaudit |
| parameter yang diadaptasi | tidak dapat diaudit | tidak dapat diaudit |
| skor OOD native | tidak dapat diaudit | tidak dapat diaudit |
| pemakaian sampel unknown untuk gradien | tidak dapat diaudit | tidak dapat diaudit |

## Status

- **LU-OSTTA: BLOCKED-METHOD** (tidak ada kode resmi). Port "tanpa mengubah loss, filter, atau hiperparameter" tidak
  mungkin: semua itu harus direkonstruksi dari makalah, yang merupakan keputusan metodologis. Sesuai §3 X12, tidak ada
  nilai yang dikarang dan tidak ada GPU yang dijalankan.
- **PAF-KIP: BLOCKED-METHOD** (alasan sama; URL di prompt 404, repo penulis hanya README).
- X12-R1 tidak dapat dievaluasi. K2 plug-in di atas pesaing: BLOCKED (tidak ada logit).
- §5 butir 5 menyatakan LU-OSTTA tidak boleh dikorbankan; ini bukan pengorbanan karena waktu, melainkan kode yang tidak
  tersedia. Dicatat sebagai keterbatasan di `CLAIMS_LEDGER.md`.

## Keputusan peneliti (2026-12-13, `amendment_A20_x12`)

- **LU-OSTTA:** email ke penulis dikirim 13 Des 2026; tunggu sampai 5 Jan 2027, repo dicek mingguan. Kode resmi rilis: port ke
  ViT-B/16. Tidak rilis: implementasi ulang dari makalah, dengan amandemen semua keputusan port lebih dulu, lalu cek
  reproduksi CIFAR-10-C + SVHN-C (target Acc 89,34 / AUROC 98,56; selisih AUROC > 3 poin = berhenti dan lapor). Label:
  "LU-OSTTA (our reimpl., adapted to ViT-B/16)". GPU hanya setelah X5, X6, dan X1-X8 selesai.
- **PAF-KIP:** dilepas, tidak dijalankan dan tidak diimplementasi ulang (kode belum dirilis).

## Log cek repo LU-OSTTA

| tanggal | HEAD | isi |
|---|---|---|
| 2026-12-13 | `7277164` | README saja |
| 2026-12-15 | `7277164` | tidak berubah, README saja (cek mingguan) |
