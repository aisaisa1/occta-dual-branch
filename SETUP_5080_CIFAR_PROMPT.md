# Prompt for the 5080: download and organise CIFAR data, then run the CIFAR pilot (paste everything between the lines)

---

Tugas baru: pilot CIFAR (DOCO vs VRDD di CIFAR-10-C + SVHN-C) dijalankan di 5080. Balas singkat dalam Bahasa Indonesia.
Setelah setiap tahap, laporkan 3–5 baris lalu **berhenti dan tunggu "lanjut"**. Hanya satu job GPU dalam satu waktu.
Kalau pekerjaan stage A2/SM10 sedang berjalan, tunggu sampai selesai dulu.

Baca dulu `research_integration/cifar_pilot/PROTOCOL_CIFAR_PILOT.md` (termasuk Clarifications dan Amendment B1) dan
`research_integration/cifar_pilot/run_cifar.py`. Protokolnya sudah dibekukan oleh PC 3060, jadi jangan diubah.

## Tahap 1: unduh dan rapikan (CPU/jaringan)
Root data: `D="/media/aisya/Data/Dual Branch/data"`. Arsip unduhan disimpan di `"/media/aisya/Data/Dual Branch/_downloads"`,
bukan di dalam `data/`. Cek sisa disk dulu; total kebutuhan sekitar 9 GB arsip + 12 GB hasil ekstrak.

| File | Sumber | Ukuran persis (byte) |
|---|---|---|
| `CIFAR-10-C.tar` | `wget -c "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1" -O CIFAR-10-C.tar` | 2.918.471.680 |
| `cifar-10-python.tar.gz` | `wget -c https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` | 170.498.071 |
| `SVHN-C.tar.gz` (file UniEnt) | `gdown 1IxX_2rtw0_RB4ewADEOB4icW7Idkje8P -O SVHN-C.tar.gz`. Kalau gdown gagal: `curl -L -o SVHN-C.tar.gz "https://drive.usercontent.google.com/download?id=1IxX_2rtw0_RB4ewADEOB4icW7Idkje8P&export=download&confirm=t"` | 6.257.824.342 |

Ekstrak ke `"$D"`. Hasilnya harus:
```
data/CIFAR-10-C/           20 file .npy (15 korupsi + gaussian_blur, saturate, spatter, speckle_noise, labels)
data/SVHN-C/               20 file .npy (nama sama)
data/cifar-10-batches-py/  data_batch_1..5, test_batch, batches.meta
```

Verifikasi:
- sha256 harus sama dengan PC 3060:
  - `CIFAR-10-C/labels.npy` = `e6d972b1238665d8ef54aae5affe8e292dda1eb88a6840bf0f5988cdb649da7b`
  - `CIFAR-10-C/gaussian_noise.npy` = `269c7f8f1b896cb96cf194814171d0cfc6d73a1546cd718ba629756a906ecaf1`
  - `SVHN-C/gaussian_noise.npy` = `88033fb1a17988d533ffdce2808db83b774c45ec1f75a13f97954d700434cde5`
  - `cifar-10-batches-py/test_batch` = `f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831`
  - `_downloads/cifar-10-python.tar.gz` = `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`
- bentuk array (pakai `np.load(..., mmap_mode="r")`): setiap korupsi CIFAR-10-C (50000, 32, 32, 3) uint8; setiap korupsi
  SVHN-C (130160, 32, 32, 3) uint8.

Laporkan, lalu berhenti.

## Tahap 2: siapkan environment (CPU)
Tambahkan ke `env_5080.sh` lalu `source`:
```
export CIFAR_ROOT="/media/aisya/Data/Dual Branch/data"
export DOCO_DATA_ROOT="$VRDD_DATA_ROOT"
```
Uji CPU: `python -B -c "import research_integration.cifar_pilot.run_cifar as C; x,y=C.cifar10c('gaussian_noise'); o=C.svhnc('gaussian_noise'); print(x.shape, o.shape, y[:5])"`
Hasilnya harus `(10000, 32, 32, 3) (10000, 32, 32, 3) [3 8 8 0 6]`.

## Tahap 3: GPU, satu per satu (urutan wajib)
```
python -B research_integration/cifar_pilot/run_cifar.py features
python -B research_integration/cifar_pilot/run_cifar.py head          # laporkan clean_test_acc
python -B research_integration/cifar_pilot/run_cifar.py gate --p1-root "$VRDD_P1_ROOT"
```
- **gate** harus PASS: ke-20 batch identik bit per bit dengan cache P1 5080. Kalau FAIL, berhenti dan laporkan (tampilkan
  `max|d|` per batch). Run CIFAR tidak boleh dijalankan.
- Kalau gate PASS, jalankan 4 lengan berurutan (log ke `research_integration/cifar_pilot/log_run_<arm>.txt`):
```
for arm in SRC A0 PO_LR PO_LR_ALL; do python -B research_integration/cifar_pilot/run_cifar.py run --arm $arm || break; done
python -B research_integration/cifar_pilot/run_cifar.py report
```
- Setelah korupsi pertama lengan A0 selesai, laporkan waktu per korupsi dan VRAM puncak (perkiraan total).

## Tahap 4: laporan
Laporkan tabel `report`: SRC, DOCO, VRDD → ACC, AUROC, FPR95, OSCR, H, serta keputusan (dH, dACC, verdict) sesuai protokol.
Commit `head.pt` (metadata), `PILOT_RESULTS.json`, log ringkas, dan isi `cifar10_features.npz` **jangan** di-commit
(besar), ke branch `setup-5080`. Push, lalu berhenti.

---
