# Paper audit of alternative frozen candidates (DRAFT, not a protocol; no download, no GPU) - 2026-11-21

Deferred until E3 and audit R are evaluated. Sources checked on the web on 2026-11-21; items marked "unverified" were not
confirmed and must be checked on the model card before any protocol.

| Candidate | Official checkpoint | IN-1K head of DINOv2-lc type? | Reported IN-1K | License | Main risk |
|---|---|---|---|---|---|
| DINOv2-L/14 (control) | torch.hub `dinov2_vitl14_lc` | yes, official linear head | (in use; DB0 62.21 source-only on our streams) | Apache-2.0 | - |
| DINOv3 ViT-L/16 | HF `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated form) | **no official head**: official IN-1K head only for the 7B model; community MIT probe `yberreby/dinov3-in1k-probes` (87.44% IN-1K val, their own measurement) | 90.2 IN-ReaL (official) | DINOv3 License (custom, gated) | head not official -> non-equivalent comparison; license terms for a thesis to be checked |
| SigLIP 2 ViT-L/16 | timm `ViT-L-16-SigLIP2-*` (OpenCLIP) | no: zero-shot text head | unverified | Apache-2.0 (timm card) | zero-shot head != linear head; DB0 CLIP-L (zero-shot) failed G-DET |
| PE-Core-L14-336 | HF `facebook/PE-Core-L14-336` | no: zero-shot text head | 83.5 zero-shot (model card) | Apache-2.0 | 336 px input (about 2.25x tokens of 224); zero-shot head |
| EVA-02-CLIP-L/14 | timm `eva02_large_patch14_clip_224.merged2b_s4b_b131k` | no: zero-shot | 79.8 (L/14) / 80.4 (L/14+) zero-shot, paper; which one the timm file is: unverified | check card | zero-shot head |
| EVA-02-L/14 fine-tuned IN-1K | timm `eva02_large_patch14_448.mim_m38m_ft_in1k` | **yes, supervised IN-1K head** (labelled source data, allowed) | 89.57 top-1 (timm table) | check card | 448 px (about 4x tokens of 224): runtime and VRAM; fine-tuned on IN-1K train only (val = our ID images: fine) |

Notes for a future protocol (only if E3 passes):
- Equal-head rule: prefer candidates with a supervised or official IN-1K linear head (DINOv2-lc, EVA-02 ft_in1k,
  DINOv3 + community probe as a labelled exception). Zero-shot CLIP-style heads are a separate category (DB0 precedent).
- Selection by teacher value, not standalone ACC: both-wrong rate with VRDD, ACC on routing-rejected knowns (audit R),
  pseudo-label accuracy of the E3 pool; attribution always (VRDD+cand) - (DOCO+cand).
- Data-overlap risk: web-scale pretraining (WebLI, merged-2B, LVD) may contain images close to the OOD sets (Places, SUN,
  iNaturalist); report it as a limitation, it cannot be ruled out.
- Max 2 candidates. Likely shortlist: EVA-02-L ft_in1k (equal head, strongest), DINOv3-L + probe (same family as control).

Sources: github.com/yberreby/dinov3-in1k-probes; arxiv.org/pdf/2603.22570 (CanViT, Table 11);
ai.meta.com/resources/models-and-libraries/dinov3-license; huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m;
huggingface.co/timm/ViT-L-16-SigLIP2-512; arxiv.org/abs/2502.14786; huggingface.co/facebook/PE-Core-L14-336;
arxiv.org/pdf/2303.15389 (EVA-CLIP); huggingface.co/timm/eva02_large_patch14_clip_224.merged2b_s4b_b131k;
huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in1k.
