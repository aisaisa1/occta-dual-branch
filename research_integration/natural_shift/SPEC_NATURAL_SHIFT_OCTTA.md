# SPEC: natural-shift OCTTA stream (NS) for DOCO+, PACE and TRIADE

Written 2026-12-09, before any data audit or run. Status: **DEFERRED**. No GPU and no data build until the trigger below.
5080 only; no 3060 data. Once frozen (see "Freeze"), no rule below moves after any number is seen.

## Trigger (researcher decision 2026-12-09)
NS runs only after TRIADE has an enhancement that passed its confirmation rule (SM13 claim "TRIADE-MLL2 improves
TRIADE", or SM14 confirmation, or a later confirmed SM). If none is confirmed, NS waits for a new researcher decision.
Reason: method results take priority over additional datasets.

## Why
ImageNet-C and LAION-C are synthetic distortions. NS tests OCTTA on natural distribution shifts with the same frozen
ViT-B/16 (augreg2) + ImageNet-1k head and the same DINOv2-L/14 lc head: nothing is retrained.

## Domains and order
| domain | dataset | classes present | approx. images |
|---|---|---|---|
| D1 | ImageNet-V2 (matched-frequency) | 1000 | 10,000 (10 / class) |
| D2 | ImageNet-Sketch | 1000 | 50,889 (~50 / class) |
| D3 | ImageNet-R | 200 (R200) | 30,000 |
| D4 | ImageNet-A | 200 (A200) | 7,500 |
- Primary order O1 = D1 -> D2 -> D3 -> D4 (milder to harder); secondary order O2 = reverse. Continual, no reset.
- The sizes above are to be verified by the data audit; the audit's numbers replace them in the frozen copy.

## Known / unknown: same-style class split (no cross-dataset unknowns)
- Known label set K is fixed for the whole stream. Let I = R200 ∩ A200 (official wnid lists of the two datasets).
  If |I| >= 100: K = the first 100 classes of a permutation of I with numpy default_rng(2026).permutation (sorted
  wnids as input). If |I| < 100: K = I, and |K| is reported.
- In every domain: knowns = images whose class is in K; unknowns = images of that SAME domain whose class is not in K
  (D1, D2: from 1000 - K; D3: R200 - K; D4: A200 - K). Known and unknown therefore share the rendering style, so a
  style cue cannot separate them.
- Unknown share r = 0.50 per domain: n_unk = n_known, drawn without replacement by default_rng(2026 + domain index).
  Every image appears at most once in the whole stream (no recurrence across domains).
- Batch order inside a domain: a fixed shuffle of knowns + unknowns by default_rng(4052 + domain index); batch 64.
- Not in the primary stream: ImageNet-O (2,000 images, same images would recur) and the existing far-OOD sets
  (Places365, Textures, ...; style mismatch). Either may be a descriptive secondary analysis only.

## Label space and scoring
- Adaptation runs on the full 1000-way head, exactly as in the IN-C / LAION-C protocol (methods unchanged).
- Evaluation restricts every classifier (ViT branches after K2, DINOv2 lc) to the K columns: ACC = argmax over K;
  every energy / detection score uses the K columns only (lse over K). K2 is computed on features as before; only its
  output logits are masked.
- Metrics per domain: ACC (knowns), AUROC (known vs unknown), H = 2 ACC AUROC / (ACC + AUROC); mean over the 4 domains.

## Systems
DOCO+ (A0 with P1), PACE (F+K2+DINOv2), TRIADE (TRIADE+DINOv2+K2), and the confirmed TRIADE enhancement. All with the
frozen configs; no tuning on NS. Seeds 1-3 (prompt initialisation, as in the main protocol), both orders.

## Decision (stated now)
Unit = (order, domain), seed mean; 8 units.
- Primary claim "the confirmed TRIADE enhancement improves over DOCO+ on natural shifts" iff mean dH > 0 over the 8 units
  and dH > 0 in >= 6/8 units.
- Secondary (descriptive, no claim): enhancement vs TRIADE, TRIADE vs PACE, PACE vs DOCO+; per-domain table; seed SD.
- With 8 units no p-value is the basis of a claim; Wilcoxon p and a bootstrap over the 3 seeds are reported only.

## Data audit (CPU, 5080; first step after the trigger)
- Locate V2, Sketch, R, A on the 5080 data disk (closed-set already used A / R / Sketch): file counts, class lists,
  sha256 manifest. Missing data is listed and downloaded only after researcher approval.
- Compute I, K, per-domain n_known / n_unk; write `natural_shift/NS_SPLIT.json` (K wnids, sample lists, seeds, hashes).

## Harness (implementation note to be written after the audit)
- New streams in the 5080 runner via the P1-cache path used for LAION-C (build_p1-style cache per order, A0 parity gate
  on every batch for seed 1, label / sample-id hash per domain).
- DINOv2-L/14 lc cache for all NS samples (batch 128, fp16, as the existing caches).

## Limitations to report
- DINOv2's pretraining set LVD-142M was built by retrieval around curated sources including ImageNet; its lc head is
  trained on ImageNet-1k. Overlap with V2 / Sketch / R is possible and cannot be excluded.
- Domain sizes are unequal (V2 small); K-masking changes the chance level versus the 1000-way protocol.
- Two orders and four domains: evidence of direction, not a large-sample test.

## Freeze
Before the data audit is run, this file is committed again as the frozen copy with the audit-independent parts
unchanged; after the audit, only the size table and |K| are filled in (no rule edited), in a dated amendment.
