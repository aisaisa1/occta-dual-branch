# GEO-FC checkpoint and resume manifest

- **Layout:** one process per domain. Domain i resumes from `runs/main/GEO/<i-1>/boundary_state.pt`, its own chain.
- **Domain 0:** starts from the verified P1 stream start.
- **Interruptions:** none.

| Domain | Status | Batches | Boundary SHA256 | outputs.npz SHA256 | Runtime (s) | Peak (GiB) |
|---|---|---|---|---|---|---|
| 00_gaussian_noise | COMPLETE | 156 | `b989eb75ea7f8e86…` | `57257a497b6aac80…` | 273 | 5.85 |
| 01_shot_noise | COMPLETE | 156 | `1ed8868dba0b69a3…` | `b2081ff03169a305…` | 258 | 5.78 |
| 02_impulse_noise | COMPLETE | 156 | `c627bb051e538050…` | `513121ceaa05a5ae…` | 261 | 5.84 |
| 03_defocus_blur | COMPLETE | 156 | `ac647ed226e39196…` | `c02a6de59e89e7e6…` | 259 | 5.97 |
| 04_glass_blur | COMPLETE | 156 | `95362bba8b9e72b5…` | `937ccbae398964f5…` | 259 | 5.64 |
| 05_motion_blur | COMPLETE | 156 | `ecdf62549e7a7265…` | `ef963fedff11a473…` | 260 | 5.90 |
| 06_zoom_blur | COMPLETE | 156 | `30a31296842f905a…` | `b6d2f1ca95bc766e…` | 260 | 5.96 |
| 07_snow | COMPLETE | 156 | `16421d6da53327ce…` | `70c516aeb96b9398…` | 264 | 6.43 |
| 08_frost | COMPLETE | 156 | `2398b26446dfa6eb…` | `c8efe20cb8a7a3b3…` | 264 | 6.26 |
| 09_fog | COMPLETE | 156 | `4955e31ed199b87d…` | `89398e3d528740c4…` | 264 | 6.01 |
| 10_brightness | COMPLETE | 156 | `d5e1cf2442324213…` | `0c1b5aac0f5fdf3b…` | 268 | 7.13 |
| 11_contrast | COMPLETE | 156 | `45ae4a996fa17fa1…` | `126136db51897864…` | 263 | 6.28 |
| 12_elastic_transform | COMPLETE | 156 | `77d839f7655f371d…` | `bb52a242b351be3a…` | 262 | 6.01 |
| 13_pixelate | COMPLETE | 156 | `d1aad968b38b9ed9…` | `8ff15015e83999b3…` | 263 | 6.64 |
| 14_jpeg_compression | COMPLETE | 156 | `f13e5e13d0726ace…` | `9b6bb10975f451b9…` | 264 | 6.14 |

**A0:** the cached P1 stream `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365` (hashes in `FREEZE.json` → `p1_reference`). It was reused after the preflight parity checks (PREFLIGHT_REPORT items 3 and 10).
