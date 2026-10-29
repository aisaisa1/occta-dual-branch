# ImageNet-C / Places365-C data asset audit

Current reproduction verdict: **READY_FOR_REAL_SMOKE**.

Configured DATA_ROOT: `D:\datasets\DOCO`. No dataset acquisition, generation, smoke, or benchmark was executed.

| Asset | Expected path | Found? | Structure valid? | Counts | Blocking issue |
|---|---|---|---|---|---|
| Exact ViT checkpoint (verified separately) | `C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\hf-cache\hub\models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k\snapshots\063c6c38a5d8510b2e57df480445e94b231dad2c\model.safetensors` | Yes | Yes | 346284714 bytes; 86567656 parameters; 1000 outputs | None |
| Bundled ImageNet class mapping | `C:\Users\s2\cl try\DOCO\imagenet\robustbench\data\imagenet_class_to_id_map.json` | Yes | Yes | 1000 entries | None |
| Bundled evaluator image list | `C:\Users\s2\cl try\DOCO\imagenet\robustbench\data\imagenet_test_image_ids.txt` | Yes | Yes | 50000 entries | None |
| Bundled LAION 5k image list (not this evaluator's input) | `C:\Users\s2\cl try\DOCO\imagenet\robustbench\data\imagenet_test_image_ids_5k.txt` | Yes | Yes | 5000 entries | None |
| ImageNet train (DOCO source) | `D:\datasets\DOCO\ImageNet\train` | Yes | Yes | 1000 class directories, 1281167 images | None |
| ImageNet val (preparation/reference) | `D:\datasets\DOCO\ImageNet\val` | Yes | Yes | 1000 class directories, 50000 images | None |
| ImageNet metadata | `D:\datasets\DOCO\ImageNet\meta.bin` | Yes | Yes | 1000 synsets, 50000 validation synsets | None |
| ImageNet devkit (alternative to meta.bin) | `D:\datasets\DOCO\ImageNet\ILSVRC2012_devkit_t12.tar.gz` | Yes | Yes | 2568145 bytes; MD5 fa75699e90414af021442c21a62c3abf | None |
| Places365 original validation | `D:\datasets\DOCO\PLACES365\val_256` | Yes | Yes | 36500 immediate images; 36500 recursive images | None |
| ImageNet-C gaussian_noise | `D:\datasets\DOCO\ImageNet-C\gaussian_noise\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C gaussian_noise | `D:\datasets\DOCO\PLACES365-C\gaussian_noise\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C shot_noise | `D:\datasets\DOCO\ImageNet-C\shot_noise\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C shot_noise | `D:\datasets\DOCO\PLACES365-C\shot_noise\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C impulse_noise | `D:\datasets\DOCO\ImageNet-C\impulse_noise\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C impulse_noise | `D:\datasets\DOCO\PLACES365-C\impulse_noise\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C defocus_blur | `D:\datasets\DOCO\ImageNet-C\defocus_blur\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C defocus_blur | `D:\datasets\DOCO\PLACES365-C\defocus_blur\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C glass_blur | `D:\datasets\DOCO\ImageNet-C\glass_blur\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C glass_blur | `D:\datasets\DOCO\PLACES365-C\glass_blur\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C motion_blur | `D:\datasets\DOCO\ImageNet-C\motion_blur\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C motion_blur | `D:\datasets\DOCO\PLACES365-C\motion_blur\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C zoom_blur | `D:\datasets\DOCO\ImageNet-C\zoom_blur\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C zoom_blur | `D:\datasets\DOCO\PLACES365-C\zoom_blur\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C snow | `D:\datasets\DOCO\ImageNet-C\snow\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C snow | `D:\datasets\DOCO\PLACES365-C\snow\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C frost | `D:\datasets\DOCO\ImageNet-C\frost\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C frost | `D:\datasets\DOCO\PLACES365-C\frost\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C fog | `D:\datasets\DOCO\ImageNet-C\fog\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C fog | `D:\datasets\DOCO\PLACES365-C\fog\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C brightness | `D:\datasets\DOCO\ImageNet-C\brightness\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C brightness | `D:\datasets\DOCO\PLACES365-C\brightness\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C contrast | `D:\datasets\DOCO\ImageNet-C\contrast\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C contrast | `D:\datasets\DOCO\PLACES365-C\contrast\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C elastic_transform | `D:\datasets\DOCO\ImageNet-C\elastic_transform\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C elastic_transform | `D:\datasets\DOCO\PLACES365-C\elastic_transform\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C pixelate | `D:\datasets\DOCO\ImageNet-C\pixelate\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C pixelate | `D:\datasets\DOCO\PLACES365-C\pixelate\5\val_256` | Yes | Yes | 36500 flat images | None |
| ImageNet-C jpeg_compression | `D:\datasets\DOCO\ImageNet-C\jpeg_compression\5` | Yes | Yes | 1000 synsets; 5000/5000 selected paths; 50000/50000 full-list paths; 50000 total images | None |
| Places365-C jpeg_compression | `D:\datasets\DOCO\PLACES365-C\jpeg_compression\5\val_256` | Yes | Yes | 36500 flat images | None |

## Found bundled assets

```json
{
  "map_count": 1000,
  "map_sha256": "b1c9c3a901b0910ac844cabe252e7fe4b29b2660a4fbc448cb82f4e7e122b2d5",
  "evaluator_list_count": 50000,
  "evaluator_unique_paths": 50000,
  "evaluator_list_sha256": "bc784396a6fabc1658e6dc60955dcb27d33e822c1675f1a982442ede52644217",
  "evaluator_list_class_count": 1000,
  "evaluator_list_samples_per_class": {
    "50": 1000
  },
  "laion_5k_list_count": 5000,
  "laion_5k_list_sha256": "41859fb6c645b32e24c698de00fd5867d7a25c886ddc41e78eaa087cb75e41a2",
  "lists_identical_in_order": false,
  "official_first_5000_class_count": 997,
  "official_first_5000_samples_per_class": {
    "6": 176,
    "5": 182,
    "7": 115,
    "8": 63,
    "11": 9,
    "4": 153,
    "1": 37,
    "3": 142,
    "2": 79,
    "10": 15,
    "9": 23,
    "12": 3
  },
  "official_first_5000_overlap_with_laion_5k": 5000,
  "smoke_first_64_class_count": 63
}
```

The ImageNet-C evaluator reads the 50,000-entry imagenet_test_image_ids.txt, then Subset(np.arange(NUM_EX)) selects its first 5,000 entries for the official condition (first 64 for a short diagnostic). It does not read the separately named LAION 5k list. Mapping indices cover 0–999.

## Explicit locations checked

```json
[
  {
    "path": "C:\\Users\\s2\\cl try\\DOCO\\datasets",
    "exists": false,
    "is_directory": false
  },
  {
    "path": "C:\\Users\\s2\\cl try\\datasets",
    "exists": false,
    "is_directory": false
  },
  {
    "path": "C:\\Users\\s2\\datasets",
    "exists": false,
    "is_directory": false
  },
  {
    "path": "C:\\datasets",
    "exists": false,
    "is_directory": false
  },
  {
    "path": "D:\\datasets",
    "exists": true,
    "is_directory": true
  },
  {
    "path": "D:\\datasets\\DOCO",
    "exists": true,
    "is_directory": true
  },
  {
    "path": "D:\\stamp_lib\\datasets",
    "exists": false,
    "is_directory": false
  },
  {
    "path": "C:\\mnt\\d\\stamp_lib\\datasets",
    "exists": false,
    "is_directory": false
  }
]
```

No automatic DATA_ROOT choice was made. Results do not assert that every directory on C: or other research repositories was searched.

## Original evaluation sequence

gaussian_noise -> shot_noise -> impulse_noise -> defocus_blur -> glass_blur -> motion_blur -> zoom_blur -> snow -> frost -> fog -> brightness -> contrast -> elastic_transform -> pixelate -> jpeg_compression

## Exact missing-asset actions

1. Select an actual root and set `$env:DATA_ROOT` in the current PowerShell session. `D:\datasets\DOCO` is an example, not an existing dataset.
2. Obtain original ILSVRC2012 training images and devkit from the official ImageNet sources in README.md (lines 66–70). Extract per-synset training images into `<DATA_ROOT>/ImageNet/train/<wnid>/`. Keep the original devkit archive under ImageNet unless correct meta.bin already exists.
3. Clean ImageNet val is documented for preparation/reference, but is not read by this target's DOCO source-statistics or ImageNet-C evaluation path. Obtain/organize it when doing clean-val checks or dataset generation that actually requires it.
4. Obtain official ImageNet-C from https://zenodo.org/records/2235448 and retain all 15 corruption folders and severity 5 synset/file names. Use the checkout's prescribed image list; do not replace missing entries with other images.
5. Obtain Places365 `val_256.tar` from the README source https://aistudio.baidu.com/datasetdetail/219760 and extract the flat val_256 directory into `<DATA_ROOT>/PLACES365/val_256`. Original Places365 is a preparation prerequisite; if genuine complete Places365-C already exists, evaluation does not read the clean directory.
6. Generate Places365-C only with the existing `generate_one_dataset('places365')` procedure shown in next_steps.md. It preserves all 15 original functions, severity 5, Resize((224,224)), filename-relative hierarchy and default parameters. No generation was started.
7. After real assets exist: `micromamba run -n doco --cwd imagenet python ../reproduction_setup/audit_data_assets.py --data-root "$env:DATA_ROOT"`. Resolve all relevant asset/provenance checks before Phase D.

Counts and successful decoding alone cannot prove original dataset/corruption provenance. No source entropy-filter completion or real mixed-loader/model/metric check has been performed at this boundary.

No runnable smoke command is issued while the verdict is BLOCKED. Exact commands and evidence for the checkpoint already completed are in installation_log.md and checkpoint_validation.json.
