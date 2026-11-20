# GEO-T1 run manifest

- **Run tag:** `main`. Launched 2026-11-15 14:39 and finished 20:14:40. **75/75 domains EXIT 0**, every `COMPLETE.json` reads `complete: true` with 156 batches. Queue log: `logs/main_queue.txt`.
- **Places365 GEO:** reused from GEO-FC `geo_full_continual/runs/main/GEO`, hash-verified by `FREEZE.json` (`--verify-full` OK after the run).
- **A0:** the cached P1 streams `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\<stream>`, hash-verified by `FREEZE.json`.
- **Hashes:** `outputs`, `boundary` and `batches.csv` below are SHA-256 values recomputed from the files.

| stream | # | domain | runtime s | peak GiB | outputs.npz | boundary_state.pt | batches.csv |
|---|---|---|---|---|---|---|---|
| textures | 00 | gaussian_noise | 271 | 5.28 | `a9b6cff491da084a` | `02a03c3915a12d46` | `4a9eb2aa79ebf270` |
| textures | 01 | shot_noise | 258 | 5.38 | `4bd73b23e46a4234` | `2a9c29b22785541f` | `1d89b6172f61ba1d` |
| textures | 02 | impulse_noise | 261 | 5.19 | `a5a2959db72d1f5b` | `3147f91b76697584` | `cc59eb7036d24a1a` |
| textures | 03 | defocus_blur | 257 | 5.34 | `c983aa07522f65d7` | `1afa34c5773512a5` | `97aa0fe20bfbfc1b` |
| textures | 04 | glass_blur | 257 | 5.14 | `8a49ca82fa090d0d` | `154ba1ee41778e9e` | `da2e181dddc47741` |
| textures | 05 | motion_blur | 257 | 5.29 | `e85b24dd68b863e3` | `1ff0e6582f6f645a` | `0c41a5c9d4cbe6f2` |
| textures | 06 | zoom_blur | 257 | 5.03 | `9d0515d6b9330bcd` | `e6f1ae5a8af849ea` | `12d336fd70e8c974` |
| textures | 07 | snow | 259 | 5.28 | `62b333ce08836ad8` | `bf7014b58dc5966d` | `0c933a5e6751f5de` |
| textures | 08 | frost | 259 | 5.82 | `3ba56338044eb524` | `843f76cb43e6bb99` | `4695fd89f1c057c2` |
| textures | 09 | fog | 261 | 6.19 | `e1a170773cf4023a` | `9648c3fcbf588e85` | `13e44c0f85679545` |
| textures | 10 | brightness | 263 | 6.05 | `06c5371563b25948` | `e79e15a34561c44d` | `7990402d5344a3c3` |
| textures | 11 | contrast | 262 | 5.95 | `b54d8b7548ffc291` | `3ef7fad288061df7` | `7d0992848ce36717` |
| textures | 12 | elastic_transform | 261 | 5.94 | `50ffdd948e664e41` | `1c6caf09d1f17c13` | `95e4a1297f486992` |
| textures | 13 | pixelate | 262 | 5.89 | `beaf76cc8ffc1633` | `a722897b82ab6e07` | `c6866b2a1c0f4c97` |
| textures | 14 | jpeg_compression | 260 | 5.89 | `3145a3a1014d0e75` | `e2489156891bc029` | `4f2358fc09bd6556` |
| inaturalist | 00 | gaussian_noise | 272 | 5.59 | `21684dee1ba8cad4` | `553cf6c9927eaf8c` | `e27e30728d0185cd` |
| inaturalist | 01 | shot_noise | 259 | 5.14 | `bbb76930c7de51de` | `c49195f375ae542e` | `266130dbed8b750b` |
| inaturalist | 02 | impulse_noise | 260 | 5.89 | `7a4a746128e89bfc` | `07dde92b4e5368f4` | `342c9eeb48ad025a` |
| inaturalist | 03 | defocus_blur | 255 | 4.79 | `bb296cba2337e9e9` | `2804a8893750af00` | `f8e64e00034b59d5` |
| inaturalist | 04 | glass_blur | 256 | 5.52 | `f5dd60a9d819ba68` | `cb2d1bbafdd9b415` | `240e9cb5ca870048` |
| inaturalist | 05 | motion_blur | 256 | 5.35 | `446dc079741a880b` | `b677ab6873e0584c` | `8c29e07d50be0847` |
| inaturalist | 06 | zoom_blur | 258 | 5.66 | `ad2f33c12718385c` | `11e04b288b523998` | `51d292d893f88482` |
| inaturalist | 07 | snow | 260 | 5.36 | `a0088d54c053f9f8` | `2bcd357fa396fc44` | `16f3a25fbdcced70` |
| inaturalist | 08 | frost | 262 | 5.83 | `195cbc2a4139e81c` | `a107b10fb56382ec` | `7dca1d1b402f6706` |
| inaturalist | 09 | fog | 261 | 6.42 | `fd3fc44d225da785` | `5a87a7e455cce75d` | `c1411cb6347d619c` |
| inaturalist | 10 | brightness | 262 | 6.01 | `6fb70628f02359e0` | `f5b51e7e59c0a260` | `c65dea6669b1a750` |
| inaturalist | 11 | contrast | 261 | 5.88 | `cc782c143ec30c25` | `af2f6aaeb6f0d6e0` | `880000ed4c3fd6ef` |
| inaturalist | 12 | elastic_transform | 260 | 6.18 | `2ec744d75a5de499` | `a3c45e9b29f8f5ea` | `b6e87697548aaae9` |
| inaturalist | 13 | pixelate | 260 | 5.83 | `f94832257f46107a` | `c6369ae2dd613017` | `d8e8cdbd7919b11c` |
| inaturalist | 14 | jpeg_compression | 259 | 5.63 | `f1798d73f4612368` | `bfa285399ab64119` | `0eb8c8251d0ad570` |
| sun | 00 | gaussian_noise | 276 | 5.88 | `40ec36c8e8aff2e3` | `448fe316050ad8c4` | `a0a84921fcde50ca` |
| sun | 01 | shot_noise | 261 | 5.63 | `ad5e7295a457b17d` | `be44ea5edab898d7` | `f460cba39b485807` |
| sun | 02 | impulse_noise | 263 | 5.68 | `de8f726c7136c999` | `3161000a289659d1` | `8c8e4c73621dfe73` |
| sun | 03 | defocus_blur | 258 | 5.31 | `0b3f06bef32183b8` | `90101a5e69db6e34` | `81dd83e9158e5162` |
| sun | 04 | glass_blur | 258 | 5.38 | `ec03e5124c5ac007` | `5f908fc16c14bf32` | `51fd3057653e185d` |
| sun | 05 | motion_blur | 258 | 5.98 | `735e6ee9af5fac82` | `b249d52829d79a27` | `8d9d6cabb6a19ef4` |
| sun | 06 | zoom_blur | 259 | 5.93 | `e01417747a67ad3a` | `1180e1d6cddf79dc` | `ee6d6245f369d386` |
| sun | 07 | snow | 261 | 6.34 | `4ae22f8a12c118a7` | `796d3856f170f0ab` | `41d82a257f93ccae` |
| sun | 08 | frost | 262 | 6.22 | `80021942a121acb2` | `7f1fa16b4e6af7b7` | `7615628a4f1f6220` |
| sun | 09 | fog | 262 | 6.12 | `36cc54621e293501` | `fc153f42e4a4c11b` | `d77a8132b11c59ff` |
| sun | 10 | brightness | 266 | 6.80 | `450c37be8b8e03e4` | `72cabbfa0e949853` | `cae7f8243c68ec82` |
| sun | 11 | contrast | 260 | 6.08 | `bdac16966e95e099` | `1af30b679a081852` | `088e783430251c12` |
| sun | 12 | elastic_transform | 260 | 6.38 | `f10c1d009aad9d68` | `d3e6dba07ec52fa4` | `4fcdb168fdf0a5e1` |
| sun | 13 | pixelate | 262 | 5.78 | `a1d33d4181ea0f18` | `a1afef8df80f1972` | `52d7c81c379e42c6` |
| sun | 14 | jpeg_compression | 262 | 6.12 | `288991379c762e92` | `c4586eeafd40ffa7` | `278480068a6ad8fa` |
| ssb_hard | 00 | gaussian_noise | 279 | 6.62 | `cc770c66dc26d239` | `9b07f2f71997ada2` | `b367c49b9b77d6c8` |
| ssb_hard | 01 | shot_noise | 264 | 6.48 | `bc90c0ba24ea8fd9` | `6ac8279648e26870` | `30bfde1536aa2d3e` |
| ssb_hard | 02 | impulse_noise | 265 | 6.79 | `9cd5e867716a131a` | `b58a6de95045b108` | `a069ff91045f14f3` |
| ssb_hard | 03 | defocus_blur | 261 | 5.83 | `010db7dc8024c281` | `6976fc13a75f9810` | `3624f0b48488fe81` |
| ssb_hard | 04 | glass_blur | 260 | 6.49 | `c703817d834918dd` | `a9f711151f2e26c4` | `b149b366d9803ff6` |
| ssb_hard | 05 | motion_blur | 261 | 6.28 | `ed888d84488d8052` | `c26ad3ce4539788b` | `dd42efc17427e74a` |
| ssb_hard | 06 | zoom_blur | 260 | 5.88 | `dba1f31937e59ea9` | `5f4ac9cb6384b422` | `0141ac27d2d8d873` |
| ssb_hard | 07 | snow | 265 | 6.24 | `bf686a3963264d04` | `34552aa9d5ae1b4f` | `a992534b1f50afb3` |
| ssb_hard | 08 | frost | 264 | 5.91 | `1e88eb2e3b5c8520` | `f7ba20f1077bafa7` | `b74e36e03534e42f` |
| ssb_hard | 09 | fog | 266 | 7.25 | `874e9be2f523a534` | `c357cf8ed6b2a185` | `1af842f76b15c678` |
| ssb_hard | 10 | brightness | 269 | 6.21 | `3a1a8c8e61768699` | `02f05b0e1df4437a` | `4d1757faf3a60170` |
| ssb_hard | 11 | contrast | 263 | 6.79 | `7bd57f3005cfcb86` | `a08d6e6eb9d30318` | `d076b1476b737fbb` |
| ssb_hard | 12 | elastic_transform | 263 | 6.39 | `08db48137c61dd9e` | `6837b81c17145430` | `ab74629b93ab2043` |
| ssb_hard | 13 | pixelate | 265 | 6.53 | `f068f428be87079f` | `995b4381ba2daf06` | `c167438b054e9ec6` |
| ssb_hard | 14 | jpeg_compression | 265 | 6.70 | `d57bf76f4d226032` | `57d0c52bfec393db` | `f92f7ba1a0ef4af9` |
| ninco | 00 | gaussian_noise | 273 | 5.87 | `92000c2a13e10199` | `1911e4bf827515a2` | `403d02ddf0f13bb9` |
| ninco | 01 | shot_noise | 261 | 5.82 | `39bca58b98253bb5` | `a0dcf248dda92b48` | `4ce292c8cbc63310` |
| ninco | 02 | impulse_noise | 261 | 5.62 | `fecee1e0b6789b90` | `057c692df272fc06` | `1af111698efd9fcd` |
| ninco | 03 | defocus_blur | 258 | 5.24 | `952f0801afe93d49` | `18fde51c9061e343` | `8e317ea49916fe58` |
| ninco | 04 | glass_blur | 259 | 5.60 | `439522700346296b` | `374a3d18defe3c4d` | `8e0e638845d44829` |
| ninco | 05 | motion_blur | 258 | 5.82 | `04278ca1d9e32cba` | `4672c3194a658362` | `3f3728e4569dee62` |
| ninco | 06 | zoom_blur | 259 | 5.30 | `3b861291d217eb7d` | `f660ba17df31c3d8` | `69293552e9b2bc3d` |
| ninco | 07 | snow | 261 | 5.98 | `61c75118dcd5b013` | `4f6e3327624540f8` | `98281f8fa7430a94` |
| ninco | 08 | frost | 261 | 5.79 | `96ef920beca280f1` | `a25cbc83542d4dbb` | `22b502e7f6595ea2` |
| ninco | 09 | fog | 262 | 6.38 | `46639ba700b47244` | `2826cf3c0a53ebc0` | `db287f77078d3970` |
| ninco | 10 | brightness | 264 | 6.12 | `459254907d1a98e7` | `a7b7f2545ecaffcb` | `85eb7288e7c11dbb` |
| ninco | 11 | contrast | 260 | 5.92 | `bc859cd77fcb6653` | `21db5d22bc8b22ea` | `936e22ac0c04efec` |
| ninco | 12 | elastic_transform | 261 | 5.89 | `d9d3acbf0d468174` | `2264ae7a441380a7` | `421d43fcd76506a9` |
| ninco | 13 | pixelate | 262 | 6.24 | `0850c6c2400c278e` | `42804a88ca92874f` | `2c81bbe8edb9bec4` |
| ninco | 14 | jpeg_compression | 261 | 6.22 | `02f6f835a5726583` | `2c0a11621826eac3` | `ffe7616cab2a4dee` |

**Total GEO runtime for the 5 new streams:** 19621 s (5.45 h). **Result files:** `results/` (SHA-256 below).

- `CONTINUAL_TRAJECTORY.csv`: `c811392daa9039efe985c3fcdd02ea5827bbb2cb9a4233f93a3cb1708fe3d4f2`
- `MASTER_TABLE1.csv`: `02edde9bbbdc0395af2d5ec92696a35b023183e07697e5642783d292b7b3d15a`
- `MASTER_TABLE1.md`: `c09f3d9c749e105af9b42eef5b98c83b2854d75af986820cc84034689165bae3`
- `SCORE_SHIFT_DESCRIPTIVE.csv`: `27727396b97f6a7d510d1880dadc2d4e16059482584ba0f605506be6d5bb1ffc`
- `STREAM_DELTA_TABLE.csv`: `684ca05ff3998a3788cf64acf2f7bc802b336155d6cb875dbfd8a404a171fc7e`
- `TABLE1_DECISION.json`: `2eda7879bd179154a05f9d0e85028fb6edff939c42de18ca0b9620e5ccc0306c`
- `run_table1.py`: `b175c681d408c50fdbe0d50c573535de1b6a42a1527db6f80b30db3aa4259c9d`
- `summarize_table1.py`: `dfb278e2995b0270e9df8ab7376720896305ff806fe9b08444db93a19e02286a`
- `test_table1.py`: `b54920d43e39a601d136de3f877839707a122ad2b709a344a052f8b5473b58ea`
- `BENCHMARK_PROTOCOL.md`: `f6dc298777a50852e7f4458770c42670e61b275a2ce16e3b6c1d0a53bf536b8f`
- `FREEZE.json`: `d35a4d171f1fb95a6a0f196bebfbe0d8c1a1ad3ac8d9b9db60391685db0ba5ba`
- `AMENDMENT_R1_REPORTING.md`: reporting-only change to summarize_table1.py (frozen cca9d2ac…, amended dfb278e2995b0270…)
