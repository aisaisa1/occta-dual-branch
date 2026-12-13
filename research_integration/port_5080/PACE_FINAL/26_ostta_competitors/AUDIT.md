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

## Keputusan yang dibutuhkan dari peneliti

1. Tunggu rilis kode resmi (cek ulang sebelum 20 Januari 2027), **atau**
2. Izinkan implementasi ulang dari makalah sebagai baseline "re-implemented" (berlabel jelas, hiperparameter dari makalah,
   ditulis di amandemen `A20-x` sebelum run), **atau**
3. Hubungi penulis (email di README LU-OSTTA) untuk kode pra-rilis.
