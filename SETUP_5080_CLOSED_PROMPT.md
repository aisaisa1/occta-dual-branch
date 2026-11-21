# Prompt for the 5080: closed-set CTTA harness, CPU checks ONLY (paste everything between the lines)

---

Hanya satu sesi yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia.
Hanya CPU. JANGAN menjalankan GPU (termasuk smoke `build_p1_closed`), karena langkah GPU butuh persetujuan terpisah.

0. `git pull origin main` (merge). Baca `research_integration/port_5080/PROTOCOL_CLOSED.md`.
   `source research_integration/port_5080/env_5080.sh`.
1. Bangun dan verifikasi daftar closed-set (tidak membuka gambar):
   ```
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.port_5080.closed_lists build
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.port_5080.closed_lists verify --data-dir "$VRDD_DATA_ROOT"
   ```
   Bandingkan `order_sha256` dengan nilai 3060 di `research_integration/port_5080/p1_samples/closed_imagenet_c.json`
   (`682f9ab0...`, torch 2.0.1). Kalau berbeda tapi `native_order_equal` true, itu tidak masalah (torch 5080 berbeda), tapi laporkan.
2. Cek statis builder (CPU, tanpa model):
   ```
   CUDA_VISIBLE_DEVICES= python -B -c "import research_integration.port_5080.build_p1_closed as B; print(B.patch_runtime()['patched']); L=B.load_lists(); print(len(L), len(L['gaussian_noise']['paths']))"
   ```
3. Tempelkan output langkah 1-2 dan versi torch. Commit `p1_samples/closed_imagenet_c.json` versi 5080 sebagai
   `closed_imagenet_c_5080.json` (tanpa npz) ke `setup-5080` dan push. Jangan menafsirkan.

Langkah GPU (TUNGGU persetujuan, jangan dijalankan sekarang):
  a. smoke: `python -B -m research_integration.port_5080.build_p1_closed --output-root "$VRDD_WORK_ROOT/P1CLOSED_SMOKE" --smoke-domains 1`
  b. build: `... build_p1_closed --output-root "$VRDD_WORK_ROOT/P1CLOSED"`, lalu source, lalu arm A0_ALL / PO_LR / PO_LR_ALL
     dengan VRDD_P1_ROOT="$VRDD_WORK_ROOT/P1CLOSED/P1" dan VRDD_WORK_ROOT terpisah untuk run closed.

---
