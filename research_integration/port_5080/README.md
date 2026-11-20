# port_5080: artefacts from the RTX 3060 PC for the 5080 (Linux) evaluation machine

These files replace the external drives, so no physical transfer is needed.

| File | Content |
|---|---|
| `p1_samples/<stream>.npz` | For each of the 15 domains (key prefix `NN_<corruption>__`): the exact sample list and order of the 3060 DOCO+P1 Table 1 run (`paths`, `labels`, `batch_idx`) plus its per-sample outputs (`preds`, `native_routing_mask`, `score_*`). Logits are omitted. `paths` are the original Windows strings (`D:\datasets\DOCO\...`); map the prefix to the Linux dataset root. |
| `p1_samples/<stream>_INITIAL_STATE.json` | P1 initial state record per stream |
| `p1_samples/SOURCE_SAMPLES_SHA256.json` | sha256 of each original `samples.npz` (provenance) |
| `places365_smoke/smoke_0000..0063.JPEG` | The 64 smoke images that were present in `PLACES365-C/gaussian_noise/5/val_256` on the 3060 PC. 14 of them are in the 3060 Places365 stream, domain 00. To replay that stream exactly, put them back in that folder **on a copy**, or map them via the sample list. |
| `native_source_prototype.npy` | Source bank (sha256 `90bec09fa7f633e43a06c2f2483f68197a2a80e4b4840d25df5c94e4ecd5c640`) |

Labels are for evaluation only.
