# Prompt for the 5080: CoupledShift-OCTTA data inventory (CPU, READ-ONLY) (paste everything between the lines)

---

Hanya satu sesi yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia.
READ-ONLY: jangan membuat, mengunduh, memindah, atau menghapus data; jangan menjalankan GPU; jangan mengganggu job lain.

0. `git pull origin main` (merge).
1. ```
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.coupledshift.inventory \
     --root "/media/aisya/Data/Dual Branch/data" --out research_integration/coupledshift/inventory_5080 \
     > research_integration/coupledshift/inventory_5080.txt 2>&1
   ```
2. Tempelkan isi `inventory_5080.txt`. Jangan menafsirkan.
3. Commit `research_integration/coupledshift/inventory_5080.txt` dan folder `inventory_5080/` (CSV + JSON, tanpa gambar) ke
   `setup-5080`, lalu push.

---
