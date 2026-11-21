# CoupledShift-OCTTA: feasibility and novelty audit (2026-11-21; CPU / read-only; no data created or downloaded)

Hypothesis: OCTTA performance is biased when known (ID) and unknown (OOD) samples carry different corruption severities, and
when the OOD prevalence changes within a continual stream.

## 1. Literature-gap matrix (web-checked 2026-11-21; "not found" is not proof of absence)
| Work | Corruption families | ID severity | OOD corrupted? | ID vs OOD severity independent | OOD prevalence | Prevalence changes within a stream | Continual |
|---|---|---|---|---|---|---|---|
| ImageNet-C (Hendrycks & Dietterich, ICLR 2019) | 15 x 5 severities | 1-5 | n/a (closed set) | n/a | n/a | n/a | used by CTTA |
| ImageNet-C-Bar (Mintun et al., NeurIPS 2021) | 10 new, perceptually dissimilar to C | yes | n/a | n/a | n/a | n/a | no |
| 3DCC (Kar et al., CVPR 2022) | 3D-aware (depth/geometry) | yes | n/a | n/a | n/a | n/a | no |
| LAION-C (Li et al., ICML 2025) | 6 synthetic, OOD for web-scale models | intensity levels | n/a | n/a | n/a | n/a | no |
| OSTTA / UniEnt (CVPR 2024) protocol | ImageNet-C, CIFAR-C | 5 | yes, **same corruption** | not found | 1:1 | no | partly |
| DOCO (CVPR 2026) | ImageNet-C, LAION-C; 6 OOD-C sets | 5 (and a severity-1 study) | yes, same corruption and **same severity** (code: one `severity` for both, imagenet/octta_data.py `_load_with_ood`) | **no** | kappa 0.1-0.5 (fixed per run) | no | yes |
| Li & Shelhamer, TMLR 2026 (arXiv 2606.01973) | CIFAR-10-C, ImageNet-C (+ ImageNet-O-C, Textures-C) | 5 | yes | not found | 25 / 50 / 75 % | not found | no |
| FS-OOD (Yang et al. 2022), ImageNet-FS-X (2025) | covariate-shifted ID vs semantic OOD | n/a | OOD not corrupted to match | notes existing benchmarks do not control ID/OOD covariate differences | fixed | no | no (no adaptation) |
| AUTO (test-time OOD detection, 2303.12267) | - | - | - | - | flexible mixture | mentioned ("ever-shifting") | online, but not corruption-continual OCTTA |

**Gap:** a factorial OCTTA protocol with ID severity independent of OOD severity, crossed with a time-varying OOD prevalence
inside one continual stream, with an explicit control for corruption-as-shortcut. Each element exists separately
(severity sweeps; fixed-ratio sweeps; FS-OOD's covariate/semantic split); the crossing in a continual adaptive setting was
not found.

## 2. Data on the RTX 5080 (to be confirmed by `inventory.py`; nothing is created)
Known from earlier sessions: complete datasets live in `/media/aisya/Data/Dual Branch/data`; ImageNet-C severities 1-4 and
LAION level 1 were missing on the 5080 at the last audit (must come from official sources, Zenodo 2235448 / HF
`ekyleyang/DOCO-LAION-C`). OOD-C sets exist at severity 5 (all six). OOD-C at severities 1-4 very likely do not exist and
would have to be generated with `make_C_corruption/corruption_data_preparation.py` (Apache-2.0 code).
**Reproducibility defect:** that generator draws from global `np.random` without a seed, so a generated image is not
reproducible. A benchmark build needs a wrapper seeding each image with seed = int(sha256(relpath|corruption|severity)[:8], 16)
and recording a sha256 per output image.
Licenses (to verify on each source page before any release): ImageNet and derivatives (ImageNet-C, SSB-Hard from
ImageNet-21K) non-commercial research terms; Places365, SUN, iNaturalist subsets, Textures (DTD), NINCO each under their own
terms. Consequence: release generation code + manifests (file lists, seeds, hashes), not corrupted images.

## 3. Benchmark design
Factors: ID severity s_id in {1, 3, 5}; OOD severity s_ood in {1, 3, 5} (diagonal = DOCO's coupled setting);
prevalence pi: fixed {0.1, 0.5} and schedules with the same mean (ramp 0.1 -> 0.5, step, burst); stream order {standard,
reversed}; OOD set {Places365 (far), SSB-Hard (near)}.
Pilot (compute-saving): s_id, s_ood in {1, 5} (2 x 2, includes both swap cells), pi in {0.5 fixed, ramp 0.1 -> 0.5 (mean 0.3)
vs fixed 0.3}, Places365 only, 5 corruptions (one per family: gaussian_noise, defocus_blur, snow, contrast,
jpeg_compression), standard order, seed 1; methods Source, DOCO, VRDD-1x.
Stream construction (needs a new loader, not a change of upstream code): per domain draw n_ID known samples and
n_OOD = round(pi_t / (1 - pi_t) * batch_ID) unknowns per batch from the OOD-C set at s_ood; sample lists, class mapping
(ImageNet index = sorted wnid order), per-batch prevalence and seeds stored in a manifest with sha256.
Compute (5080, from E3/XD timings: about 2.2 min per 10k-sample domain for one adapting arm): pilot = 4 cells x 3 prevalence
conditions x 2 adapting methods x 5 domains -> about 120 domain-runs, about 4-5 GPU hours; Source is inference only. Data
generation (CPU): Places365-C at severity 1 for 5 corruptions, 5 x ~36.5k images (or a 5k subset per corruption), plus
ImageNet-C s1 for 5 corruptions (download).

## 4. Metrics
ACC (known only), AUROC (known vs unknown), H = harmonic mean of ACC and AUROC (DOCO), FR_S = fraction of knowns rejected and
FA_U = fraction of unknowns accepted at a threshold fixed **before** the stream (from the source model on clean labelled
source data, 95% known TPR), subgroup disparity = metric(cell) - metric(diagonal cell with the same s_id), and swap asymmetry
= metric(s_id=1, s_ood=5) - metric(s_id=5, s_ood=1) after normalising by the diagonal; continual drift = slope of per-domain
metric over stream position and last-third minus first-third.
Prevalence and AUROC: AUROC = P(s(known) > s(unknown)) depends only on the two class-conditional score distributions, so for
a frozen model it is invariant to pi (up to sampling noise); FR_S and FA_U are rates and invariant too. Any AUROC change with
pi in TTA therefore measures how prevalence alters the *adaptation* (and thus the conditional score distributions), not a
property of the metric. Control: the Source model's AUROC across pi must be flat; prevalence-dependent metrics (precision,
F1) are reported separately and never mixed with AUROC.

## 5. Shortcut and semantic-novelty controls
- Corruption-only detector: a label-free low-level score (e.g. Laplacian variance / high-frequency energy / JPEG blockiness),
  evaluated per cell with labels only for scoring. A cell where this detector alone reaches AUROC > 0.65 measures
  "severity difference", not semantic novelty; such cells are reported but flagged and excluded from semantic claims.
- Semantic novelty separately: diagonal cells (same corruption and severity for both) and a clean-clean cell.
- Swap symmetry: both (1, 5) and (5, 1) cells, so a method cannot win by always treating "more corrupted" as unknown.
- Reproducibility: fixed sample lists, class mapping, seeds (stream order, OOD draw, corruption per image), sha256 of every
  list and generated image, environment hash.

## 6. Baselines and GO/NO-GO (fixed before any pilot run)
Baselines: Source (no adaptation), DOCO, VRDD-1x; optional OSTTA / UniEnt configs already in imagenet/cfgs.
GO for a full benchmark if, in the pilot, at least one holds **in a cell whose corruption-only AUROC <= 0.65** and with an
effect larger than the 3-seed sd measured on the diagonal (or >= 2 pp if only one seed): (a) the method ranking by H changes
between the diagonal and an off-diagonal cell; (b) an off-diagonal cell shifts ACC, AUROC or H by >= 3 pp vs its diagonal
cell for an adapting method but not for Source (adaptation-induced bias); (c) a prevalence schedule changes H by >= 2 pp vs a
fixed pi with the same mean. NO-GO otherwise: the effect is covered by DOCO's ratio and severity studies.

## 7. Novelty and decision
Novelty: moderate. It is an evaluation/protocol contribution: decoupled ID/OOD severity, within-stream prevalence change and a
shortcut control for OCTTA. Not new as separate ingredients. As an independent Q1 paper: **not on current evidence**; a
benchmark paper needs a pilot showing that rankings or conclusions change (GO above), several methods, and a release.
Realistic placement: a chapter/analysis section of the thesis, or a benchmark/workshop paper if the pilot gives GO.
Priority: below the method line (E6 pending), per the standing rule that method experiments preempt extra datasets.
Next step allowed now: run `inventory.py` on the 5080 (read-only). Data generation, downloads and the pilot need approval.

Sources: DOCO github.com/ekyle0522/DOCO and the CVPR 2026 paper; arXiv 2606.01973; arXiv 2404.06065 (UniEnt); arXiv
2506.16950 (LAION-C); arXiv 2204.05306 (FS-OOD); arXiv 2501.18463 (ImageNet-FS-X); arXiv 2306.09301 (OpenOOD v1.5);
arXiv 2303.12267 (AUTO). ImageNet-C, ImageNet-C-Bar and 3DCC cited from prior knowledge (not re-checked in this audit).
