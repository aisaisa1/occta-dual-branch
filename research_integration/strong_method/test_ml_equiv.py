"""GPU check: the ML per-layer loop reproduces PromptViT.forward_features and layers_cls_features_with_prompts."""
from research_integration.geo_full_continual import run_geo as R
from research_integration.hguc_e0 import update_e0 as e0
import torch
from research_integration.e0028_compat.stream_start import P1_DATA_DIR
cfg, _ = R.rt.load_native_config("places365", "P1", __import__("pathlib").Path("E:/DOCO_SM/gpu_logs"), R.rt.Path(P1_DATA_DIR), False)
torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic = True
m = e0.doco.configure_model(e0.load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, e0.ThreatModel.corruptions).cuda(), cfg).eval()
x = torch.randn(8, 3, 224, 224, device="cuda")
with torch.no_grad():
    v = m.vit; h = v.norm_pre(m.prompt_injection(v._pos_embed(v.patch_embed(x)))); cls = []
    for i, blk in enumerate(v.blocks):
        h = blk(h)
        if i < 11: cls.append(v.blocks[i + 1].norm1(h[:, 0]))
    f = v.norm(h); cls.append(f[:, 0])
    ref = m.forward_features(x); lc = m.layers_cls_features_with_prompts(x)
print("features bitwise:", torch.equal(f, ref), "max", float((f - ref).abs().max()))
print("per-layer CLS max diff:", float((torch.cat(cls, 1) - lc).abs().max()))
