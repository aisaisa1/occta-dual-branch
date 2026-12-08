# PART 10 source moments (A10)

300 ImageNet train images (RandomState(0), list `source300_list.csv`), native source ViT-B/16 (timm vit_base_patch16_224 = robustbench Standard_VITB), f = W⁺(z − b) with K2's head, σ with ddof 1.

- A0 transform (primary): Resize 256 + CenterCrop 224 + ToTensor (robustbench Res256Crop224, no extra Normalize).
- P1 transform (sanity): the same + Normalize(0.5, 0.5).

| quantity | value |
|---|---|
| head_equals_K2_W_b | True |
| sanity_mu_P1new_vs_3060_rel | 0.086042216214246 |
| sd_P1new_vs_3060_median_ratio | 0.9970840513050614 |
| mu_A0_vs_3060_rel | 0.1674410045732887 |
| sd_A0_vs_3060_median_ratio | 0.9334892036054088 |
| list_sha256 | 8d9866f6f3f4d66ac320593a8cf6166df5b5b7041f43542fedbc6f6da5e43e4c |

The transported `source_stats_3060.pt` (DOCO train_info) is the secondary moment set (sensitivity row only).
