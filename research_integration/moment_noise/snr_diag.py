"""MN-SNR: gradient agreement of DOCO's adaptation loss vs admitted-set size n, at fixed P1 states (GPU, no state change).

For P1 boundary states after domains 0, 4, 9 (entering shot_noise, motion_blur, brightness):
  pool = images A0 admitted (P1 native_routing_mask) in the first 24 batches of the next domain (no labels used)
  for n in NS: 8 pairs of disjoint random subsets (numpy seed fixed) -> g_A, g_B = d(L_stat + beta L_reg)/d prompt
  report cos(g_A, g_B), sign agreement (fresh AdamW single step ~ sign(g)), L_stat value.
Writes results/SNR.csv and results/SNR.json. Read-only w.r.t. all experiment state.
"""
import csv
import json
from pathlib import Path

from research_integration.geo_full_continual import run_geo as R  # installs archived runtime

import numpy as np  # noqa: E402
import torch  # noqa: E402

G, rt = R.G, R.rt
HERE = Path(__file__).resolve().parent
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365")
P1_PROTOCOL = "bdde0a381bc11ce82e822ce9bc46d7a8a8beab32087fc81bd0c2486b2ecb07fd"
STATES = (0, 4, 9)
NS = (8, 16, 31, 64)
PAIRS = 8


def loss_fn(model, x, raw_cls, beta):
    from research_integration.hguc_e0 import update_e0 as e0
    doco = e0.doco
    feats = model.model.forward_features(x)[:, 0]
    std, mean = torch.std_mean(feats, dim=0)
    src_std, src_mean = model.train_info[0].to(std), model.train_info[1].to(mean)
    l_stat = torch.norm(std - src_std, p=2) + torch.norm(mean - src_mean, p=2)
    l_reg = torch.norm(doco.pairwise_cosine_matrix(feats) - doco.pairwise_cosine_matrix(raw_cls), p="fro")
    return l_stat + beta * l_reg, float(l_stat)


def main():
    from research_integration.hguc_e0 import update_e0 as e0
    from research_integration.e0028_compat.integrity import use_p1_image_root
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    R.verify()
    initial = json.loads((P1 / "INITIAL_STATE.json").read_text())
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    e0.OUT = out / "snr_tmp"
    e0.OUT.mkdir(exist_ok=True)
    rows = []
    rng = np.random.default_rng(20261116)
    for s in STATES:
        nxt = s + 1
        dd = P1 / "domains" / f"{nxt:02d}_{G.DOMAINS[nxt]}"
        meta = json.loads((dd / "metrics.json").read_text())
        with np.load(dd / "samples.npz") as z:
            paths, labels, mask = z["paths"], z["labels"], z["native_routing_mask"].astype(bool)
        e0.DOMAIN, e0.CORRUPTION = nxt, G.DOMAINS[nxt]
        use_p1_image_root(e0, paths, meta["sample_id_sha256"], rt.paths_hash)
        rt.install_target_transform("P1")
        cfg, _ = rt.load_native_config("places365", "P1", e0.OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        base = e0.load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, e0.ThreatModel.corruptions).cuda()
        prompted = e0.doco.configure_model(base, cfg)
        opt = e0.setup_optimizer(e0.doco.collect_params(prompted), cfg)
        model = e0.doco.DOCO(prompted, opt, ema_alpha=cfg.OPTIM.DOCO_EMA_ALPHA, warmup_step=cfg.OPTIM.STEPS,
                             gmm_pool_size=cfg.OPTIM.DOCO_GMM_POOL_SIZE, reg_beta=cfg.OPTIM.DOCO_BETA, lr=cfg.OPTIM.LR)
        rt.load_boundary_state(P1 / "domains" / f"{s:02d}_{G.DOMAINS[s]}" / "boundary_state.pt", model, s, P1_PROTOCOL,
                               R.PINS["checkpoint"][1], initial["initial_state_sha256"])
        tf = e0.p1_build_eval_transform(cfg)
        xs = []
        for b in range(24):
            xb = e0.batches(paths, labels, tf, [b])[0][0]
            xs.append(xb[torch.from_numpy(mask[b * 64:(b + 1) * 64])])
        X = torch.cat(xs)
        saved = model.adapted_prompt_stats[2].cuda()
        model.model.prompts = torch.nn.Parameter(saved.clone())
        model.model.train()
        with torch.no_grad():
            raw_all = torch.cat([model.model.forward_raw_features(X[i:i + 64].cuda())[:, 0] for i in range(0, len(X), 64)])
        for n in NS:
            for p in range(PAIRS):
                idx = rng.permutation(len(X))[: 2 * n]
                gs, ls = [], []
                for part in (idx[:n], idx[n:]):
                    model.model.prompts.grad = None
                    loss, l_stat = loss_fn(model, X[part].cuda(), raw_all[part], model.reg_beta)
                    g, = torch.autograd.grad(loss, model.model.prompts)
                    gs.append(g.detach().flatten().double())
                    ls.append(l_stat)
                cos = float(torch.nn.functional.cosine_similarity(gs[0], gs[1], dim=0))
                sign = float((torch.sign(gs[0]) == torch.sign(gs[1])).double().mean())
                rows.append({"state_after_domain": s, "next_domain": G.DOMAINS[nxt], "n": n, "pair": p, "pool": len(X),
                             "grad_cos": cos, "sign_agreement": sign, "l_stat_A": ls[0], "l_stat_B": ls[1]})
            r = [x for x in rows if x["state_after_domain"] == s and x["n"] == n]
            print(s, G.DOMAINS[nxt], n, "cos %.3f sign %.3f L_stat %.2f" % (np.mean([x["grad_cos"] for x in r]),
                  np.mean([x["sign_agreement"] for x in r]), np.mean([x["l_stat_A"] for x in r])), flush=True)
        del model, prompted, base
        torch.cuda.empty_cache()
    with (out / "SNR.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {f"n={n}": {k: float(np.mean([x[k] for x in rows if x["n"] == n])) for k in ("grad_cos", "sign_agreement", "l_stat_A")} for n in NS}
    (out / "SNR.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
