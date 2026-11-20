# Prompt for the 5080: SM10 screen, then dual-backbone stage 0 automatically (paste everything between the lines)

---

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.

## 0. Rapikan (CPU)
- Kalau laporan A2 belum di-commit: commit `SETUP_5080_REPORT.md` (bagian A2), `PAIRED_5080_places365_s1.json`,
  `PARITY_A_places365.json`, Note N1, dan file dataset_tree ke `setup-5080`, lalu push.
- `git pull origin main` (merge). Baca:
  - `research_integration/strong_method/PROTOCOL_SM10.md`;
  - `research_integration/dual_backbone/PROTOCOL_DB0.md`;
  - `research_integration/dual_backbone/chain_after_sm10.sh`.
- `source research_integration/port_5080/env_5080.sh`. Pastikan `pip show` menunjukkan timm 1.0.9. `torch.hub` perlu
  internet untuk DINOv2.

## 1. Jalankan SM10 dan rantai DB0 di background (keduanya sekarang, rantai menunggu SM10 sendiri)
```
nohup env VRDD_HARNESS=run_sm10 bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR_EG 1 main > research_integration/port_5080/logs/sm10.out 2>&1 &
nohup bash research_integration/dual_backbone/chain_after_sm10.sh > research_integration/dual_backbone/chain.log 2>&1 &
```
Rantai otomatis berjalan setelah SM10 selesai 15/15, satu job GPU per waktu:
1. DB0 inferensi: 6 model beku × {places365, ssb_hard};
2. `build_p1 ssb_hard`;
3. VRDD PO_LR dan PO_LR_ALL ssb_hard seed 1;
4. `stage0_analyze`, hasilnya di `research_integration/dual_backbone/STAGE0_REPORT.txt`.

Perkiraan total 3–4 jam. Progres bisa dipantau di `research_integration/dual_backbone/chain.txt`.

## 2. Begitu SM10 selesai (CPU, jangan ganggu rantai)
Laporkan verdict SM10 sesuai protokol:
- ACC rata-rata 15 domain `PO_LR_EG` vs `PO_LR` (5080) dan jumlah domain yang menang;
- `python -B -m research_integration.port_5080.paired --p1-root "$VRDD_P1_ROOT" --runs-root "$VRDD_WORK_ROOT/DOCO_SM/runs" --cls-arm PO_LR_EG`, lalu bandingkan H VRDD-EG vs VRDD-K1;
- purity set yang di-admit, dihitung dari `outputs.npz` (`used & labels>=0`), untuk PO_LR_EG vs PO_LR.

## 3. Begitu rantai selesai
Laporkan isi `STAGE0_REPORT.txt` dan keputusan G-CLS, G-DET, dan G-ENS sesuai `PROTOCOL_DB0.md`. Sertakan params dan
waktu per model dari `$DB0_OUT/META.json`. Commit `STAGE0_REPORT.txt`, `chain.txt`, dan JSON hasil ke `setup-5080`
(jangan commit logits), push, lalu berhenti.

Kalau ada FAILED di salah satu langkah: berhenti, laporkan log-nya, dan jangan memperbaiki kode harness sendiri.

---
