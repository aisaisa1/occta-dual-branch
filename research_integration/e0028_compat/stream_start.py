"""Stream-start (domain 0 = gaussian_noise) support for the frozen E0028 runner, without editing run_p3b.py.

Two hooks, active only when the registered domain is stream domain 0:

1. `make_stream_start_model` replaces `update_e0.make_model` (which needs a previous-domain boundary state that does not
   exist for domain 0). It reproduces P1 `run_stream` start for places365/P1: install the P1 target transform,
   `load_native_config` (seeds RNG_SEED=1), `build_native_model` (DOCO + `obtain_src_stat` on P1's DATA_DIR), then
   verifies the runtime contract and config identity hash against the cached P1 `INITIAL_STATE.json`.
   `reset_model_if_needed(model, 0)` in P1 is a no-op (should_reset falsy) and is not called.

2. `PrefixGuard` replaces `run_p3b.step` for exactly the first `n_prefix` calls, which `run_p3b.execute` makes for the
   native prefix batches 0..19 (pre-registered as native in VAL_PROTOCOL_GEO_K.md). Batch 0 is DOCO's 50-step
   bootstrap, which `oracle_ub.step` rejects by design (it asserts one optimizer step). For those calls it runs the plain
   native forward exactly as P1's `get_metrics` does (`torch.no_grad()`, `model(x)`) and reports bitwise equality of
   logits and routed mask with the P1 cache. It refuses any call that is not the next native prefix batch (paths,
   arm 'NONE', mask == cached native mask). From call n_prefix + 1 on it delegates to the real `step`, unconditionally:
   every selector-controlled window batch (20..39) goes through the frozen code path.
"""
import json

import numpy as np
import torch

P1_DATA_DIR = r"D:\datasets\DOCO"  # DATA_DIR in E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365\config\native_config.yaml
STREAM_START_DOMAIN = "gaussian_noise"


def make_stream_start_model(e0, rt, initial, log):
    if e0.DOMAIN != 0 or e0.CORRUPTION != STREAM_START_DOMAIN:
        raise RuntimeError("stream-start model requested for a non-initial domain")
    _, installed = rt.install_target_transform("P1")
    if not installed:
        raise RuntimeError("P1 target transform not installed")
    cfg, args = rt.load_native_config("places365", "P1", e0.OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
    if str(cfg.DATA_DIR) != P1_DATA_DIR:
        raise RuntimeError(f"DATA_DIR {cfg.DATA_DIR} != P1 {P1_DATA_DIR}")
    # same determinism flags as update_e0.make_model (and as conf.py sets for P1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model, build_s = rt.build_native_model(cfg, args)
    contract = rt.validate_runtime_contract(model, cfg, "P1")
    expected = initial["runtime_contract"]
    got = json.loads(json.dumps(contract))
    mismatched = sorted(k for k in set(expected) | set(got) if expected.get(k) != got.get(k))
    if mismatched:
        raise RuntimeError("stream-start runtime contract differs from P1 INITIAL_STATE: "
                           + json.dumps({k: {"expected": expected.get(k), "got": got.get(k)} for k in mismatched}))
    identity_hash = rt.canonical_json_hash(rt.runtime_config_identity_for_arm(cfg, "P1"))
    if identity_hash != initial["config_identity_sha256"]:
        raise RuntimeError("stream-start config identity hash differs from P1 INITIAL_STATE")
    if model.adapted_prompt_stats is not None or len(model.ood_scores_pool) != 0:
        raise RuntimeError("stream-start model is not fresh")
    model.eval()  # P1 get_metrics calls model.eval() at domain start
    log({"stream_start": True, "data_dir": P1_DATA_DIR, "build_s": build_s,
         "runtime_contract_equal_initial_state": True, "config_identity_sha256": identity_hash,
         "source_std_hash": contract["source_std_hash"], "source_mean_hash": contract["source_mean_hash"]})
    return model, cfg


class PrefixGuard:
    def __init__(self, real_step, paths, native_mask, n_prefix, log):
        self.real_step, self.paths, self.native_mask = real_step, paths, native_mask
        self.n_prefix, self.log, self.calls = n_prefix, log, 0

    def __call__(self, model, arm, batch, ref_mask, cached_logits):
        if self.calls >= self.n_prefix:
            return self.real_step(model, arm, batch, ref_mask, cached_logits)
        b = self.calls
        sl = slice(b * 64, (b + 1) * 64)
        if arm != "NONE" or not np.array_equal(np.asarray(ref_mask, bool), self.native_mask[sl]):
            raise RuntimeError(f"prefix call {b}: not a native prefix batch")
        if [str(p) for p in batch[2]] != [str(p) for p in self.paths[sl]]:
            raise RuntimeError(f"prefix call {b}: batch paths are not native batch {b}")
        with torch.no_grad():
            output = model(batch[0].cuda())
        got = output[0].detach().float().cpu().numpy()
        own = output[4].detach().cpu().numpy().astype(bool)
        logits_equal = bool(np.array_equal(got, cached_logits))
        mask_equal = bool(np.array_equal(own, self.native_mask[sl]))
        self.calls += 1
        if self.calls == self.n_prefix:
            if model.adapted_prompt_stats is None or len(model.ood_scores_pool) != model.gmm_pool_size:
                raise RuntimeError("after the native prefix the model is not in the refine regime with a full FIFO")
            self.log({"prefix_batches": self.n_prefix, "prefix_complete": True})
        detail = {}
        if not (logits_equal and mask_equal):  # diagnostics only; the decision stays bitwise
            diff = np.abs(got.astype(np.float64) - cached_logits.astype(np.float64)) if got.shape == cached_logits.shape else None
            detail = {"shape_got": list(got.shape), "shape_ref": list(cached_logits.shape),
                      "max_abs_diff": None if diff is None else float(diff.max()),
                      "n_diff_elements": None if diff is None else int((got != cached_logits).sum()),
                      "first_diff_index": None if diff is None or not (got != cached_logits).any()
                      else [int(i) for i in np.argwhere(got != cached_logits)[0]],
                      "mask_disagreements": int((own != self.native_mask[sl]).sum()),
                      "own_mask_count": int(own.sum()), "ref_mask_count": int(self.native_mask[sl].sum())}
        return {"logits_bitwise_p1": logits_equal, "own_mask_equal_native": mask_equal, "detail": detail}
