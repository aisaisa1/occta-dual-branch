# E0-B bounded counterfactual execution

## Provenance and commands

- Source code: repository HEAD `990b595e63f14ce80a4fc1c0bd289babaa803888` plus isolated `research_integration/hguc_e0/` changes. Native `imagenet/method/doco.py`, P1/SCDC runners and full-run configs were not edited.
- Data: `E:\DOCO`; primary cached P1 sample/state artifacts: `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365\domains\*`; checkpoint SHA256 `32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b`; ImageNet-1K and WordNet 3.0 mapping as in `E0_INPUT_AUDIT.md`. P1 `CenterCrop(224)+ToTensor()+Normalize(.5,.5,.5)`, seed 1, severity 5, batch 64, beta .5, AdamW LR .1, prompt 8, source stats 300, original DOCO loss.
- Interpreter: `reproduction_setup\.runtime\mamba\envs\doco\python.exe`, PyTorch 2.0.1+cu117, RTX 3060. No package/data downloads.
- Tested: `& $py -B -m unittest research_integration.hguc_e0.test_serialization research_integration.hguc_e0.test_update_contract -v` (8/8 pass); `& $py -B -m research_integration.hguc_e0.summarize_e0b` (state/probe/outcome validation PASS).
- Execution: `& $py -B -m research_integration.hguc_e0.run_e0 --phase update --execute` (glass); the same with `--trial-id defocus_40 --domain defocus_blur --probe-start 40`, then `--trial-id shot_60 --domain shot_noise --probe-start 60`. The recovered routed-only preflights and changes in selection feasibility are documented in `E0_B_PROTOCOL_AMENDMENT.md` and `E0_UPDATE_FAILURE.md`.

## Exact trial protocol

Each branch loaded the P1 state after the preceding corruption and replayed its native prefix to the earliest feasible batch (`glass=3`, `defocus=1`, `shot=3`), with cached logits bitwise equal on every prior batch. E0-B computed actual pre-update native cosine OOD scores and source-standardized raw-feature distances with bounded forwards. It selected wrong-known near G1 and far G3 samples by the frozen WordNet shortest-path cutpoints, matched on MSP <=0.10 and entropy <=0.50 nats; CONF independently selected non-near wrong-known cases with the same calipers. RANDOM drew non-near wrong-known cases with seed 101. The oracle/control arms each used k=3/4/2 images respectively, a single original DOCO refinement step, and the same pre-arm model/prompt/optimizer/source statistics/FIFO/RNG. NATIVE retained its 33/19/34 admitted images. HIER-NORM rescaled the post-step prompt delta to the native live-step norm; its unscaled optimizer delta is reported separately. Unknown or held-out labels never entered a DOCO loss; oracle labels determined only which known update images were supplied.

Each arm used exactly the same future mixed-order 128-known + 128-unknown probe within its domain, disjoint from its update batch. The three probes have zero shared physical-image basenames. ACC is known top-1; AUROC is ID-positive **negative entropy** from classifier logits; `H=2*ACC*AUROC/(ACC+AUROC)` matches P1. FR_S and FA_U are computed by read-only native FIFO/KMeans routing on probe batches. They are **not** based on a fitted target-label threshold.

## Measured changes (post minus pre)

| Domain | Arm | Selected (known/unknown) | ΔACC | ΔAUROC | ΔH | ΔFR_S | ΔFA_U |
|---|---|---:|---:|---:|---:|---:|---:|
| glass | NATIVE | 33 (22/11) | +.0078 | +.0070 | +.0078 | +.0078 | +.0156 |
| glass | RANDOM | 3 (3/0) | +.0156 | +.0242 | +.0190 | +.0234 | -.0078 |
| glass | CONF=FAR | 3 (3/0) | -.0078 | +.0179 | -.0001 | -.0156 | +.0078 |
| glass | HIER-ORACLE | 3 (3/0) | +.0000 | +.0184 | +.0058 | +.0078 | +.0000 |
| glass | HIER-NORM | 3 (3/0) | +.0000 | +.0183 | +.0058 | +.0078 | +.0000 |
| defocus | NATIVE | 19 (16/3) | +.0234 | +.0161 | +.0212 | -.0938 | +.0469 |
| defocus | RANDOM | 4 (4/0) | +.0156 | +.0181 | +.0168 | -.0859 | +.0312 |
| defocus | CONF | 4 (4/0) | -.0078 | +.0189 | +.0015 | -.0781 | +.0234 |
| defocus | FAR | 4 (4/0) | +.0000 | +.0186 | +.0067 | -.0859 | +.0312 |
| defocus | HIER-ORACLE | 4 (4/0) | +.0156 | +.0175 | +.0166 | -.0859 | +.0312 |
| defocus | HIER-NORM | 4 (4/0) | +.0156 | +.0175 | +.0166 | -.0859 | +.0312 |
| shot | NATIVE | 34 (22/12) | +.0000 | -.0009 | -.0004 | -.0625 | +.0156 |
| shot | RANDOM | 2 (2/0) | +.0000 | -.0002 | -.0001 | -.0312 | +.0312 |
| shot | CONF | 2 (2/0) | +.0000 | -.0001 | -.0000 | -.0078 | +.0156 |
| shot | FAR | 2 (2/0) | -.0156 | -.0195 | -.0174 | -.0078 | +.0234 |
| shot | HIER-ORACLE | 2 (2/0) | -.0078 | -.0103 | -.0089 | +.0078 | +.0312 |
| shot | HIER-NORM | 2 (2/0) | -.0078 | -.0103 | -.0089 | +.0078 | +.0312 |

Per-arm *pre and post* metrics, selected class indices, confidence, entropy, native score, feature distance, gradient norms/cosines, both optimizer-produced and realized step norms, runtime and CUDA peak are in the three `E0_UPDATE_RESULTS.csv` files. The shared pre-prompt hash is identical across each domain's arms and individual **mutable-state** pre-arm checkpoints (prompt, optimizer, FIFO, source stats and RNG) compare tensor-for-tensor. The frozen backbone is loaded from the same checkpoint; cached native prefix logits agree bitwise. Root glass and nested defocus/shot preflight JSONs record selection attempts and logits parity. Total arm execution times were 91.0/86.1/108.8 seconds respectively; peak allocated memory during an arm was 3941/2623/4032 MiB. The native prompt update norm was ~7.84; HIER-NORM realized norms matched it within `1e-5`, despite differing gradient norms.

## Interpretation and boundaries

Near beat FAR on held-out ΔH in all three branches (+.0059, +.0100, +.0085), but fell below RANDOM in all three (macro paired difference -.0074). CONF and FAR were the same images in glass, reducing the independent controls there. Native and oracle budgets differ by 15–32 images; their pair is not a matched causal comparison. G1 versus FAR/CONF remain imbalanced on source-feature distance, native cosine OOD score, class identity, and sometimes native admission status; the branch itself was chosen on label-dependent feasibility. Shot near reduced AUROC/H and increased FA_U by .0312; defocus near increased FA_U by .0312. Although each probe is disjoint from its branch update set, the P1 continual state may have previously seen other corrupted views of the same physical identities in earlier domains. Three domains from one seed/one OOD stream are not independent replications, so no confidence interval or novelty claim is made. Full Table 1 and a hierarchy-aware update method were not run.
