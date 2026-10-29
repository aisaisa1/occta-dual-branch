# D0 — status artifact preparation

**Status: CPU_PREFLIGHT_PASS. GPU smoke, D1, dan D2 tidak dijalankan.**

Semua path relatif di bawah mengacu pada `research_integration/dino_pr/`.
Dataset hanya dibaca. Tidak ada perubahan pada baseline `imagenet/`, source atau
output S1–S3, maupun environment native. Interpreter native dipakai read-only
hanya untuk pemeriksaan metadata; `-B` dan `PYTHONDONTWRITEBYTECODE=1` mencegah
penulisan bytecode. Tidak ada query/inisialisasi CUDA atau forward model pada
tahap persiapan ini.

## 1. Status setiap blocker

| Blocker awal | Status sekarang | Bukti |
|---|---|---|
| Source resmi DINOv2 terpin | **RESOLVED** | `artifacts/dinov2/`, checkout bersih, commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| Backbone B/14 resmi | **RESOLVED** | File lokal, SHA256, semua tensor finite, strict CPU loading PASS |
| Head ImageNet-1k 1-layer resmi | **RESOLVED** | `weight=[1000,1536]`, `bias=[1000]`; bukan head 4-layer dan tidak dilatih ulang |
| Bukti mapping 1.000 kelas | **RESOLVED: kode + metadata independen** | Semua 1.000 posisi sesuai; `mapping_evidence.json`; tidak ada remapping |
| Kandidat source dari ImageNet train | **RESOLVED** | 20.000 kandidat tetap dari 1.281.167 gambar, semuanya valid pada preflight |
| 192 gambar smoke berurutan | **RESOLVED** | 98 ID / 94 OOD; SHA256 setiap gambar dan semua indeks/path/label sesuai metadata native |
| Referensi ViT native untuk G-P (opsional) | **RESOLVED** | Memakai cache existing terverifikasi, tanpa download/perubahan cache |
| Kompatibilitas loader pretrained | **RESOLVED di CPU** | 88.123.624 parameter; hanya `prompts` trainable; `preflight_cpu.json` |
| S3 telah selesai | **BELUM DIKONFIRMASI** | Tidak memonitor sesi lain; konfirmasi pemilik sesi sebelum GPU |
| Minimal 300 source lolos entropy filter | **DEFERRED** | Kandidat sudah valid, acceptance memerlukan inference saat smoke; threshold tidak dilonggarkan |
| Paritas logits, gradien pretrained, determinisme/VRAM GPU | **DEFERRED** | Dikerjakan smoke D0, belum dijalankan |
| Akurasi/utility continual | **BELUM DIUJI** | Bukan bagian artifact preparation; tidak ada D1/D2 |

## 2. Sumber resmi, commit dan SHA256

Source implementasi: <https://github.com/facebookresearch/dinov2>, dipin ke
`7764ea0f912e53c92e82eb78a2a1631e92725fc8`.
Pin ini adalah snapshot source loader yang digunakan, bukan klaim mengetahui
commit training asli checkpoint yang dirilis pada 2023.

| Artefak lokal | Sumber resmi | Ukuran |
|---|---|---:|
| `artifacts/dinov2_vitb14_pretrain.pth` | <https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth> | 346.378.731 byte |
| `artifacts/dinov2_vitb14_linear_head.pth` | <https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_linear_head.pth> | 6.149.159 byte |

SHA256 backbone:

```text
0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73
```

SHA256 head:

```text
ea23eb0617ddd9e67ebfb007474d6de446ac58c50da08070bc2525eb5d57ca17
```

Hash dihitung dari berkas yang diunduh melalui HTTPS resmi dan kemudian dipakai
sebagai pin lokal. Tidak mengklaim publisher menerbitkan SHA256 pembanding.
`checkpoint_evidence.json` menyimpan ukuran, jumlah tensor, bentuk dan finiteness.
`weights_manifest.local.json` mengikat path, hash, source commit dan bukti mapping.

### Mapping kelas: rantai bukti

`head_class_order.local.json` diturunkan dari indeks ImageNet independen:
<https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json>,
disimpan di `artifacts/imagenet_class_index.tensorflow.json`, SHA256
`a1e7a966a1f601d39e4b43e119b3e7dd4a2ad3ea08cf69847cbaf021013767bc`.
Urutan ini bukan salinan mapping DOCO.

Pada source resmi terpin:

1. `dinov2/data/datasets/image_net.py:197–207,243–247` memakai indeks kelas
   `torchvision.datasets.ImageFolder`; `get_target:147–150` mengembalikannya.
2. `dinov2/eval/linear.py:355` menggunakan label itu langsung pada CrossEntropyLoss.
3. `dinov2/hub/classifiers.py:16–47,59–83` mengidentifikasi head sebagai
   IMAGENET1K, 1.000 output, tanpa permutasi output.
4. Urutan folder train lokal dari `ImageFolder`, indeks independen, dan mapping
   DOCO cocok **pada semua 1.000 indeks**.

`mapping_evidence.json` mengikat rantai ini dengan hash head, source commit dan
hash file kode terkait. Preflight memeriksa ikatan tersebut. Tensor checkpoint
sendiri tidak memuat nama synset; sanity check empiris memakai gambar berlabel
belum dijalankan dan tidak diklaim lulus.

## 3. Manifest input deterministik dan batas leakage

### Source: `source_candidates.local.json`

- Root: `D:\datasets\DOCO\ImageNet\train`.
- Inventori mengikuti urutan kelas/file ImageFolder, **1.281.167 gambar**.
- Pilih 20.000 posisi pertama `randperm` dengan generator lokal seed 1.
- Tidak memakai confidence, entropy, hasil routing, akurasi, atau label target
  untuk memilih/mengganti kandidat. Tidak melakukan class balancing.
- Label folder source ditambahkan setelah posisi pilihan ditentukan; hanya
  metadata. Dataset D0 mengembalikan tensor dan sample ID, tidak mengirim label
  ke model. Tidak ada training classifier.
- Ini urutan **kandidat**, bukan klaim 300 identitas terpilih sama antar-backbone.
  Filter entropy native diterapkan saat smoke tanpa penyesuaian threshold.
- SHA256 manifest:
  `bfab21c7d51db8019e18d547c475592d19869b75cc8bd5d7690326cc80b43edc`.

### Smoke: `smoke_batches.local.json`

- Stream-start ImageNet-C gaussian_noise severity 5, OOD Places365-C.
- ID: 5.000 pertama dari index file native; OOD: subset 5.000 via
  `numpy.random.RandomState(1)` atas **urutan glob native yang tidak disort ulang**.
- Pool ID||OOD berjumlah 10.000, ambil tiga batch awal dari permutasi loader
  native seed 1, batch 64. Konsumsi `base_seed` DataLoader diperhitungkan sebelum
  `randperm`; `randperm(seed=1)` langsung akan memberi prefix yang salah.
- Hasil **98 ID / 94 OOD**, dihitung sesudah seleksi; tidak dipaksakan 50:50.
- Semua 192 indeks/path/label cocok dengan kode dataset native pada interpreter
  baseline `torch=2.0.1+cu117`, melalui pemeriksaan metadata saja. Tidak membaca
  cache/output S1–S3. Loader index-only workers=0 dipakai untuk menghindari image
  worker; ini bukti urutan, bukan benchmark ekuivalensi transform.
- SHA256 isi masing-masing gambar tersimpan; source/smoke terpisah berdasarkan
  path serta identitas. Label hanya metadata, bukan masukan selector atau update.
- SHA256 manifest:
  `a16fec7672e4783ade98ada7501e7f7dcec8ac56612997faff521aa8774027a5`.

`sample_selection_evidence.json` menyimpan inventori/order hashes, 192 indeks
gabungan, counts serta hash kode/index native. Tidak ada entropy scan atau
pemilihan ulang kandidat setelah melihat hasil model.

## 4. Hasil preflight CPU

Hasil lengkap: **`preflight_cpu.json`**.

```text
status: CPU_PREFLIGHT_PASS
GPU used: false
model forward executed: false
mapping: 1000 positions match native
source candidates: 20000
smoke samples: 192
smoke image SHA256 verified: 192
images decoded/preprocessed: 20192
source/smoke disjoint: true
native metadata prefix: all 192 rows exact (torch 2.0.1+cu117)
pretrained strict CPU loader: PASS (torch 2.6.0+cu126)
head shape: [1000,1536]
parameters: 88123624
trainable parameter names: ['prompts']
unit tests: 24 PASS
```

Tidak perlu mengganti loader model: pemuatan source resmi dan state dict strict
berhasil. Preflight diperluas karena versi awal hanya memeriksa artefak bobot:
sekarang juga memeriksa manifest input, digest gambar, decoding/preprocessing,
paritas metadata native, dan loading CPU. Pemeriksaan disjoint kini mencakup
sample ID selain path. Semua perubahan kode hanya di `dino_pr/` dan diuji.

xFormers tidak terpasang pada runtime eksperimen; official plain-tensor path
menyediakan fallback PyTorch SDPA. Tidak ada instalasi atau perubahan environment.
Perilaku backward/VRAM CUDA belum divalidasi melalui keberhasilan load CPU ini.

Untuk mengulang preflight, gunakan command berikut; tambahkan `--report` dengan
nama berkas **baru** jika ingin menyimpan hasil, agar bukti lama tidak tertimpa:

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& "C:\Users\s2\cl try\ANANC\AnaNC\scripts\python.exe" -B -m research_integration.dino_pr.preflight --manifest "research_integration/dino_pr/weights_manifest.local.json" --source-candidates "research_integration/dino_pr/source_candidates.local.json" --smoke-batches "research_integration/dino_pr/smoke_batches.local.json" --decode-images --load-model-cpu --native-python "C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe" --data-root "D:\datasets\DOCO"
```

## 5. Perintah D0 smoke — disiapkan, TIDAK dijalankan

Jalankan dari root repo **hanya setelah pemilik sesi mengonfirmasi S3 selesai**:

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& "C:\Users\s2\cl try\ANANC\AnaNC\scripts\python.exe" -B -m research_integration.dino_pr.smoke --after-s3 --manifest "research_integration/dino_pr/weights_manifest.local.json" --source-candidates "research_integration/dino_pr/source_candidates.local.json" --smoke-batches "research_integration/dino_pr/smoke_batches.local.json" --native-manifest "research_integration/dino_pr/native_reference_manifest.local.json" --output-dir "research_integration/dino_pr/results/d0_smoke_001"
```

Referensi ViT memakai **cache existing** pada revisi HF
`063c6c38a5d8510b2e57df480445e94b231dad2c`, SHA256
`32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b`.
Path lengkap berada di `native_reference_manifest.local.json`; tidak disalin,
diunduh ulang, atau dimodifikasi.

**STOP di artifact preparation.** Tidak ada GPU smoke, D1, D2, source-stat
fitting melalui model, atau benchmark yang dijalankan.
