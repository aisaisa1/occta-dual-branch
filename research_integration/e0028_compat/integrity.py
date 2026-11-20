"""E0028 integrity helpers (F0010/F0011 repairs). None of them changes any computation; they only assert or record.

- `use_p1_image_root(e0)`: make update_e0.translated() read the cached P1 paths at P1's own root D:\\datasets\\DOCO
  (identity mapping), and verify every cached path of the registered batches exists there and the path list hashes
  to P1's recorded sample_id_sha256.
- `assert_no_prompt_aliasing(model)`: the saved prompt statistics live on CPU and share no storage with the
  trainable prompt or with the tensor DOCO loads from them.
- `SavedPromptWatch`: around one native step, the pre-step saved prompt tensor object is unchanged and the new saved
  prompt equals DOCO's EMA of (pre-step saved, post-step prompt), bitwise.
- `LogitCapture`: keeps a CPU copy of the last forward's logits (same pattern as P1's DomainCapture) so a parity failure
  can report max |delta logit|. PASS remains strict bitwise equality.
"""
import json
from pathlib import Path

import numpy as np
import torch

P1_ROOT = Path(r"D:\datasets\DOCO")
N_REGISTERED_BATCHES = 56  # prefix 0-19, window 20-39, probe 40-55 (run_p3b.LAYOUT start 20 for every VAL domain)


def use_p1_image_root(e0, paths, recorded_sample_id_sha256, paths_hash):
    e0.DATA = P1_ROOT
    registered = [str(p) for p in paths[: N_REGISTERED_BATCHES * 64]]
    mapped = [e0.translated(p) for p in registered]
    if any(Path(m) != Path(p) for m, p in zip(mapped, registered)):
        raise RuntimeError("P1 root mapping is not the identity on cached paths")
    missing = [p for p in registered if not Path(p).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} registered images missing at P1 root, first {missing[0]}")
    if paths_hash([str(p) for p in paths]) != recorded_sample_id_sha256:
        raise RuntimeError("cached path list does not hash to P1 sample_id_sha256")
    return {"image_root": str(P1_ROOT), "registered_images_present": len(registered), "sample_id_sha256": recorded_sample_id_sha256}


def _storage_ptr(t):
    return t.untyped_storage().data_ptr()


def assert_no_prompt_aliasing(model):
    stats = model.adapted_prompt_stats
    if stats is None:
        return {"adapted_prompt_stats": None}
    if any(s.device.type != "cpu" for s in stats):
        raise RuntimeError(f"saved prompt statistics not on CPU: {[str(s.device) for s in stats]}")
    loaded = model._get_saved_prompt_tensor()
    ptrs = {_storage_ptr(s) for s in stats}
    if _storage_ptr(model.model.prompts) in ptrs or _storage_ptr(loaded) in ptrs or loaded is stats[2]:
        raise RuntimeError("saved prompt shares storage with the trainable/loaded prompt")
    return {"stats_devices": [str(s.device) for s in stats], "storage_disjoint": True, "prompt_device": str(model.model.prompts.device)}


class SavedPromptWatch:
    def __init__(self, model):
        self.model = model
        stats = model.adapted_prompt_stats
        self.ref = None if stats is None else stats[2]
        self.ref_copy = None if stats is None else stats[2].detach().clone()

    def check(self):
        model = self.model
        new_saved = model.adapted_prompt_stats[2]
        post = model.model.prompts.detach().cpu()
        if self.ref is None:  # bootstrap batch: the saved prompt is created from the adapted prompt
            return {"bootstrap": True, "saved_equals_prompt": bool(torch.equal(new_saved, post))}
        alpha = model.ema_alpha
        expected = (1 - alpha) * self.ref_copy + alpha * post.to(dtype=self.ref_copy.dtype)  # DOCO._update_prompt_stats
        return {"pre_step_saved_object_unchanged": bool(torch.equal(self.ref, self.ref_copy)),
                "new_saved_is_new_object": new_saved is not self.ref,
                "saved_equals_doco_ema": bool(torch.equal(new_saved, expected))}


class LogitCapture:
    def __init__(self, model):
        self.last = None
        original = model.forward

        def forward(x, *args, **kwargs):
            out = original(x, *args, **kwargs)
            if isinstance(out, tuple):
                self.last = out[0].detach().float().cpu().numpy()
            return out

        model.forward = forward

    def diff(self, reference):
        if self.last is None or self.last.shape != reference.shape:
            return {"captured": self.last is not None}
        neq = self.last != reference
        d = np.abs(self.last.astype(np.float64) - reference.astype(np.float64))
        return {"max_abs_logit_diff": float(d.max()), "n_diff_elements": int(neq.sum()),
                "first_diff_index": [int(i) for i in np.argwhere(neq)[0]] if neq.any() else None}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
