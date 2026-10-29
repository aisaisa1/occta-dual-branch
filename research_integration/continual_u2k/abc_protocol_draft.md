# ABC Protocol Draft — Continual U→K in Full 1000-Class DOCO

Status: DRAFT frozen protocol for one smoke + one development run.
Deviations from the official DOCO benchmark are explicitly marked [EXT].
This is not the official DOCO benchmark and must never be reported as one.

## 1. Class universe and label mapping

- Old classes: the full ImageNet-1000 vocabulary; classifier labels
  0..999 exactly as loaded by `robustbench`/timm (no relabeling). [native]
- Acquired classes: the 10 verified NINCO classes from
  `research_integration/manifests/novel_classes.json` (identities as
  folder names, e.g. `Caracal caracal caracal`, `mbira`, ...). Expanded
  labels **1000..1009** in the manifest's sorted class order
  (alphabetical as stored). Disjoint from ImageNet-1000 by NINCO
  construction. [EXT]
- Remaining unknown: PLACES365-C samples, stream label −1, never
  assignable to any known class. [native]

## 2. Data splits (frozen; all paths pre-verified on disk)

| split | definition | count | use |
|---|---|---|---|
| Novel support | 5 clean images × 10 NINCO classes (`novel_classes.json supports`, absolute paths under `D:\datasets\DOCO\NINCO\NINCO_OOD_classes\`) | 50 | Acquisition event only (B/C); prototype init |
| Novel test | All corrupted held-out images of the 10 classes per corruption, filename-twin exclusion rule of `novel_classes.json test_rule` (885 identities; identical set under every corruption, verified in `reports/p2_replication.md`) | 885 / domain | Stream component in post-acquisition domains; metric-only labels |
| Stream ID (old) | `ImageNet-C/<corruption>/5`, first 5000 in `CustomImageFolder` order (certified convention) | 5000 / domain | Adaptation + old-class metrics (labels metric-only) |
| Stream remaining-U | `PLACES365-C/<corruption>/5/val_256`, 5000-subset via `np.random.RandomState(1)` over glob order (`octta_data._subset_ood_dataset`) | 5000 / domain | Adaptation + remaining-U metrics |
| U-cal | Within each domain's remaining-U, stream positions `index % 5 == 0` in delivered order | 1000 / domain (delivered ~998) | Acceptance threshold selection only |
| Novel supports ↔ test | Asserted filename-disjoint at startup; supports never appear in any stream | — | Integrity |

Support/test identity separation, cal/eval index disjointness, and the
ImageNet/NINCO label map are asserted at startup and recorded in the run
JSON (pattern from `code/run_admission_controls.py`).

## 3. Chronological stream [EXT where marked]

Severity 5 throughout (official setting). Corruption selection is
deterministic from directory inventory, no performance input:

1. **Domain 0 (pre-acquisition):** `gaussian_noise` — the certified
   official DOCO cell (`ood_doco.yaml` order position 1;
   `reports/phase2_doco_reproduction` ratio-50 reference: ACC 62.50%,
   entropy AUROC 73.91%). Stream = 5000 ID + 5000 remaining-U
   (10,000 → 9,984 delivered at batch 64, drop_last).
2. **Acquisition event** [EXT]: fixed position between Domain 0 and
   Domain 1. B/C compute the 10 prototypes (contract §4) from the 50
   supports and expand the head; A logs a no-op. Support labels are
   visible exactly here and never again.
3. **Domain 1 (post-acquisition #1):** `brightness` — the
   alphabetically-first ImageNet-C corruption ≠ `gaussian_noise` present
   at severity 5 in all three roots (same selection rule that pre-registered
   P2; `reports/p2_replication.md:14-17`). Stream = 5000 ID + 5000 U +
   885 novel-test (10,885 → 10,848 delivered).
4. **Domain 2 (post-acquisition #2):** `contrast` — alphabetically next
   such corruption. Same composition as Domain 1.

Within each domain, the three components are concatenated then shuffled
by the single seeded DataLoader (`generator=RandomState-seeded
torch.Generator`, `shuffle=True`, `drop_last=True`) — identical sample
identities and arrival order in A/B/C by construction. No reset between
domains (native continual behavior). Persistent adaptation state spans
the whole stream.

Predictions consumed for evaluation are the logits DOCO returns for each
batch; for the refine path these use the batch-entry prompt (no future
leakage); the 50-step bootstrap intra-batch effect is native-inherited
and identical across conditions.

## 4. Conditions

Exactly A/B/C per `integration_contract.md` §3. Fairness controls:

- Same checkpoint (HF cache `vit_base_patch16_224.augreg2_in21k_ft_in1k`),
  same `obtain_src_stat` (300 samples, ImageNet train), same seed 1,
  same hyperparameters, same initial prompt state (asserted by state
  fingerprint before Domain 0; pattern `run_doco_plain.py`).
- B and C are bitwise identical at the acquisition boundary (same head
  matrix, same prompt/stats/pool); asserted, not assumed.
- One smoke run first (shortened counts, same code path), then exactly
  one development run; no sweeps, no second seed, no tuning against
  results.

## 5. Evaluation timing and metrics

Per-sample predictions are recorded with (domain, stream position,
component, path). Group definitions:

- **old**: stream ID samples (true label 0..999, metric-only);
- **acquired**: novel-test stream samples (label 1000..1009, metric-only);
- **remaining-U**: Places365-C stream samples.

Primary/secondary metrics per (method × domain):

| metric | definition |
|---|---|
| old accuracy | argmax over labels 0..1009 restricted to old samples' true label ∈ 0..999 |
| old correct-and-accepted | old sample correct AND knownness ≥ domain threshold |
| acquired accuracy / acceptance / correct-and-accepted | same on acquired group (N/A for A) |
| remaining-U rejection / false-accept | rejected fraction / accepted fraction on remaining-U |
| known-vs-unknown AUROC | score = negative entropy of the 1010-way softmax (primary score; energy/MLS secondary), positives = old ∪ acquired, negatives = remaining-U — groups stated per domain |
| old forgetting | Domain-0 old accuracy minus later-domain old accuracy (per method) |
| acquired retention | Domain-1 acquired accuracy minus Domain-2 acquired accuracy (B/C) |
| official-style DOCO metrics | acc, AUROC(FPR95/OSCR/AUOSCR/H) on old ∪ remaining-U only, definitions copied from `octta_metrics.py`, reported in separate columns |
| adaptation admissions | per-batch ID-count and (retrospective, post-hoc only) component composition of x_id; timing, peak GPU memory, vocabulary size |

Acceptance operating point: per domain, threshold = strict order
statistic on U-cal scores accepting ≤ 5% of U-cal (frozen rule from
prior gates); thresholds recomputed per method from that method's own
U-cal scores; ties rejected.

## 6. What B-vs-C may and may not conclude

- May: on this one seed/one stream development run, whether
  adaptation-side inclusion of acquired classes in DOCO's own ID
  selection changes acquired retention, old forgetting, or remaining-U
  handling relative to classifier-only expansion, with identical
  readout and supervision.
- May not: statistical significance (single run), population claims,
  corruption-general claims, or method proposals.

## 7. Explicit deviations from official DOCO [EXT]

| official | here | why |
|---|---|---|
| 15-corruption sweep, per-corruption metrics | 3 fixed domains, chronological single stream | U→K chronology question; 15-cell rerun unauthorized and unneeded |
| OOD = one Places365 pool | + 885 novel-test samples in post-acquisition domains | acquired-class retention measurement |
| 1000-way output | 1010-way after acquisition (B/C) | the U→K extension itself |
| `octta_metrics.get_metrics` | custom evaluator (labels ≥1000, group splits); official-style metrics recomputed separately | expressiveness |
| reset at corruption_index 0 | no reset anywhere | continual-state question |

Nothing else deviates: same model, hyperparameters, batch size, seeds,
ID/OOD subset conventions, transforms (`CenterCrop(224)+ToTensor`,
`octta_data.py:31-42`), and native `forward` semantics.
