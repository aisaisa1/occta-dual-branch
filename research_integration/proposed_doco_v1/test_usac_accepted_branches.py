"""Accepted-branch validation harness for DOCO-USAC V1 (Phase 1).

Deliberately forces NATIVE_STEP / STRICT_STEP / S1 / S2 outcomes inside this
isolated harness ONLY. These are NOT real USAC adaptation decisions; the frozen
controller criteria in ``usac_core.decide`` are untouched (still covered by
``test_usac_core.py``) and no production file is modified. Monkeypatches are
process-local and restored after each scenario.

Each scenario drives the real ``run_usac._controller_forward`` execution path
on a tiny mock model (synthetic features, no ImageNet data) and verifies:
  - exact prompt deltas against a fresh-state torch AdamW step,
  - guard transformations (S1 clip to equality, S2 halving / abstain),
  - EMA statistics inputs per implemented path semantics,
  - inference timing (ID under pre-step prompt, OOD under post-step prompt),
  - sample alignment on merge by the native mask,
  - live-prompt non-mutation during candidate-preview forwards,
  - optimizer state after real-step vs guard-installed paths.
"""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_usac as ru  # noqa: E402
from usac_core import USACConfig, Decision, adamw_first_step_direction  # noqa: E402

D_FEAT = 16
N_CLASSES = 7
BATCH = 12
CFG = USACConfig()


class MockHead(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.weight = nn.Parameter(
            torch.randn(N_CLASSES, D_FEAT, generator=g) * 0.1, requires_grad=False)

    def forward_head(self, feats):
        return feats[:, 0] @ self.weight.t()


class MockViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.prompts = nn.Parameter(torch.zeros(1, 4, D_FEAT))
        self.vit = MockHead()

    def forward_features(self, x):
        return (x + self.prompts.mean(dim=1)).unsqueeze(1)

    def forward(self, x):
        return self.vit.forward_head(self.forward_features(x))


class MockDOCO:
    """Minimal DOCO-interface mock for the refine path of _controller_forward."""

    def __init__(self, device):
        self.model = MockViT().to(device)
        self.device = device
        self.reg_beta = 0.5
        self.lr = CFG.adam_lr
        self.ema_alpha = 0.999
        self.optimizer = None
        self.min_samples_for_adapt = 1
        g = torch.Generator().manual_seed(11)
        self.train_info = (torch.rand(D_FEAT, generator=g) + 0.5,
                           torch.randn(D_FEAT, generator=g))
        self.adapted_prompt_stats = None
        self.update_stats_calls = []

    def _has_adapted_prompt(self):
        return self.adapted_prompt_stats is not None

    def _get_saved_prompt_tensor(self):
        return self.adapted_prompt_stats[2].to(self.device)

    def _build_prompt_optimizer(self):
        return torch.optim.AdamW([self.model.prompts], lr=self.lr)

    def _update_prompt_stats(self, batch_mean, batch_std):
        self.update_stats_calls.append(
            (batch_mean.detach().float().cpu().clone(),
             batch_std.detach().float().cpu().clone()))
        updated = self.model.prompts.detach().cpu()
        a = self.ema_alpha
        self.adapted_prompt_stats = [
            (1 - a) * self.adapted_prompt_stats[0] + a * batch_mean.detach().float().cpu(),
            (1 - a) * self.adapted_prompt_stats[1] + a * batch_std.detach().float().cpu(),
            (1 - a) * self.adapted_prompt_stats[2] + a * updated,
        ]

    def _infer_ood(self, x_ood):
        if x_ood.shape[0] == 0:
            return None
        self.model.eval()
        with torch.no_grad():
            return self.model(x_ood)


def make_scenario(device, prompt_scale, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(BATCH, D_FEAT, generator=g).to(device)
    raw = torch.randn(BATCH, D_FEAT, generator=g).to(device)
    scores = torch.tensor([0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 2.0, 2.5,
                           3.5, 3.9, 4.2, 4.5], device=device)
    native = torch.tensor([True] * 8 + [False] * 4, device=device)
    p0 = (torch.randn(1, 4, D_FEAT, generator=g) * prompt_scale).to(device)
    model = MockDOCO(device)
    with torch.no_grad():
        model.model.prompts.copy_(p0)
    model.adapted_prompt_stats = [
        torch.zeros(D_FEAT), torch.ones(D_FEAT), p0.detach().cpu().clone()]
    state = ru.USACState("HARNESS")
    return model, x, raw, scores, native, (1.0, 5.0), p0, state


class PatchBundle:
    """Process-local monkeypatches of run_usac names; restored on exit."""

    def __init__(self, action=None, chosen=None, reason="forced_test",
                 guard_stats=None):
        self.action = action
        self.chosen = chosen
        self.reason = reason
        self.guard_stats = list(guard_stats) if guard_stats is not None else None
        self.decide_calls = []
        self.guard_calls = []
        self.mutation_records = []
        self._saved = {}

    def __enter__(self):
        self._saved["decide"] = ru.decide
        self._saved["loss_forward"] = ru._loss_forward
        self._saved["loss_at_prompt"] = ru._loss_at_prompt
        bundle = self

        def forced_decide(agreement, transfers, sizes, config=None, forced_native=False):
            frozen = bundle._saved["decide"](agreement, transfers, sizes, CFG)
            bundle.decide_calls.append({
                "agreement": agreement,
                "transfers": dict(transfers),
                "sizes": dict(sizes),
                "frozen_would_choose": (frozen.action, frozen.chosen, frozen.reason),
                "action_forced": (bundle.action, bundle.chosen),
            })
            if bundle.guard_stats is not None:
                bundle.stage = "guard"
            return Decision(bundle.action, bundle.chosen, bundle.reason)

        def loss_forward(model, x, raw, train_info, reg_beta, no_grad=True):
            out = bundle._saved["loss_forward"](
                model, x, raw, train_info, reg_beta, no_grad=no_grad)
            if getattr(bundle, "stage", "measure") == "guard" and bundle.guard_stats:
                stat = bundle.guard_stats.pop(0)
                bundle.guard_calls.append(("loss_forward", stat))
                dev = out[0].device
                return (out[0], torch.tensor(stat, device=dev), out[2], out[3], out[4])
            return out

        def loss_at_prompt(model, prompt, x, raw, train_info, reg_beta):
            live_before = model.model.prompts.detach().float().cpu().clone()
            obj_before = model.model.prompts
            out = bundle._saved["loss_at_prompt"](
                model, prompt, x, raw, train_info, reg_beta)
            live_after = model.model.prompts.detach().float().cpu()
            bundle.mutation_records.append({
                "value_equal": torch.equal(live_before, live_after),
                "object_restored": model.model.prompts is obj_before,
                "requires_grad": bool(model.model.prompts.requires_grad),
            })
            return out

        ru.decide = forced_decide
        ru._loss_forward = loss_forward
        ru._loss_at_prompt = loss_at_prompt
        self.stage = "measure"
        return self

    def __exit__(self, *exc):
        ru.decide = self._saved["decide"]
        ru._loss_forward = self._saved["loss_forward"]
        ru._loss_at_prompt = self._saved["loss_at_prompt"]
        return False


def recompute_grad_and_direction(model, x_w, raw_w, prompt):
    """Recompute g_W and closed-form d_W at `prompt` (deterministic mock)."""
    model.model.train()
    saved = model.model.prompts
    live = nn.Parameter(prompt.clone().float())
    live.requires_grad_(True)
    model.model.prompts = live
    loss, _, _, _, _ = ru._loss_forward(
        model, x_w, raw_w, model.train_info, model.reg_beta, no_grad=False)
    live.grad = None
    loss.backward()
    g = live.grad.detach().clone()
    model.model.prompts = saved
    d = adamw_first_step_direction(g, prompt, CFG)
    return g, d


def fresh_adamw_reference(model, x_w, raw_w, prompt):
    """Independent fresh-state AdamW first step on a cloned model."""
    ref = MockViT().to(model.device)
    ref.load_state_dict(model.model.state_dict())
    ref.prompts = nn.Parameter(prompt.clone().float())
    opt = torch.optim.AdamW([ref.prompts], lr=CFG.adam_lr)
    with torch.enable_grad():
        _, loss, mean, std = ru.forward_and_adapt(
            x_w, ref, opt, model.train_info, raw_cls_features=raw_w,
            reg_beta=model.reg_beta, raw_sim_matrix=ru._raw_sim(raw_w))
    return ref.prompts.detach().clone(), mean.detach(), std.detach()


def assert_close(test, a, b, atol=2e-6, rtol=1e-5, msg=""):
    diff = float((a.float() - b.float()).abs().max())
    test.assertTrue(torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol),
                    f"{msg} max_abs_diff={diff}")


class AcceptedBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required (forward_and_adapt uses .cuda())")
        cls.device = torch.device("cuda")

    def _base_checks(self, model, x, raw, scores, native, centers, state,
                     final, pre_prompt, post_prompt, action, chosen, subset):
        """Shared assertions for accepted scenarios (action taken)."""
        self.assertEqual(action, "NATIVE_STEP" if chosen == "native" else "STRICT_STEP")
        trace = state.update_trace[-1]
        self.assertEqual(trace["action"], action)
        self.assertEqual(trace["chosen"], chosen)
        self.assertEqual(len(state.alignment_checks), 2)
        for chk in state.alignment_checks:
            self.assertTrue(chk["argmax_equal"])
            self.assertLessEqual(chk["max_abs_diff"], 1e-4)

        # exact delta vs independent fresh AdamW on the chosen subset
        ref_prompt, _, _ = fresh_adamw_reference(
            model, x[subset], raw[subset], pre_prompt)
        assert_close(self, post_prompt, ref_prompt, atol=2e-6, rtol=1e-5,
                     msg="post prompt vs fresh AdamW")
        # closed-form direction equivalence
        g, d = recompute_grad_and_direction(model, x[subset], raw[subset], pre_prompt)
        assert_close(self, pre_prompt + CFG.adam_lr * d, post_prompt,
                     atol=2e-5, rtol=1e-5, msg="closed-form direction")

        # EMA: real-AdamW path feeds pre-step prompted stats of W* (native semantics)
        self.assertEqual(len(model.update_stats_calls), 1)
        pre_mean, pre_std = ru._prompted_stats(model, pre_prompt, x[subset])
        assert_close(self, model.update_stats_calls[0][0], pre_mean, atol=1e-6,
                     msg="EMA mean input")
        assert_close(self, model.update_stats_calls[0][1], pre_std, atol=1e-6,
                     msg="EMA std input")

        # optimizer state: fresh AdamW took exactly one step
        param = model.model.prompts
        self.assertIn(param, model.optimizer.state)
        opt_state = model.optimizer.state[param]
        self.assertEqual(int(opt_state["step"]), 1)
        assert_close(self, opt_state["exp_avg"], (1 - 0.9) * g, atol=1e-7,
                     rtol=1e-5, msg="AdamW exp_avg first step")

        # inference timing: ID under pre prompt, OOD under post prompt, merge by N
        self.assertTrue(torch.equal(model.model.prompts.detach(), post_prompt))
        x_id, x_ood = x[native], x[~native]
        expect_id = ru._forward_cls_and_logits(model, x_id, pre_prompt)[0]
        model.model.eval()
        with torch.no_grad():
            expect_ood = model.model(x_ood)
        assert_close(self, final[native], expect_id, atol=1e-6, msg="ID branch")
        assert_close(self, final[~native], expect_ood, atol=1e-6, msg="OOD branch")
        self.assertEqual(int(final.shape[0]), BATCH)

        # preview non-mutation
        self.assertGreater(len(state.alignment_checks), 0)
        return g

    def test_native_step_accepted_exact_adamw_delta(self):
        model, x, raw, scores, native, centers, p0, state = make_scenario(
            self.device, prompt_scale=2.0, seed=1)
        with PatchBundle(action="NATIVE_STEP", chosen="native",
                         reason="forced_test_native",
                         guard_stats=[1.0, 0.5]) as pb:
            final, _, _, loss_adapt, pre, post, action = ru._controller_forward(
                model, x, native, scores, centers, raw, state)
        self.assertEqual(pb.decide_calls[0]["action_forced"], ("NATIVE_STEP", "native"))
        trace = state.update_trace[-1]
        self.assertFalse(trace["s1_fired"])
        self.assertFalse(trace["s2_fired"])
        self.assertEqual([v for _, v in pb.guard_calls], [1.0, 0.5])
        self.assertTrue(all(r["value_equal"] and r["object_restored"]
                            for r in pb.mutation_records))
        self.assertGreater(len(pb.mutation_records), 0)
        self._base_checks(model, x, raw, scores, native, centers, state,
                          final, pre, post, action, "native", native)
        self.assertEqual(state.step_counts["real_backward"], 1)

    def test_strict_step_accepted_exact_adamw_delta(self):
        model, x, raw, scores, native, centers, p0, state = make_scenario(
            self.device, prompt_scale=2.0, seed=2)
        with PatchBundle(action="STRICT_STEP", chosen="strict",
                         reason="forced_test_strict",
                         guard_stats=[1.0, 0.5]) as pb:
            final, _, _, loss_adapt, pre, post, action = ru._controller_forward(
                model, x, native, scores, centers, raw, state)
        strict = scores <= centers[0]
        self.assertEqual(int(strict.sum()), 4)
        trace = state.update_trace[-1]
        self.assertFalse(trace["s1_fired"])
        self.assertFalse(trace["s2_fired"])
        self._base_checks(model, x, raw, scores, native, centers, state,
                          final, pre, post, action, "strict", strict)
        # subsets must induce different gradients even if the sign-normalized
        # AdamW first step direction is similar (d_S ~= d_N under sign saturation)
        g_s, _ = recompute_grad_and_direction(model, x[strict], raw[strict], pre)
        g_n, _ = recompute_grad_and_direction(model, x[native], raw[native], pre)
        self.assertGreater(float((g_s - g_n).abs().max()), 1e-4)
        self.assertEqual(state.step_counts["real_backward"], 1)

    def test_s1_trust_region_clip_exact(self):
        model, x, raw, scores, native, centers, p0, state = make_scenario(
            self.device, prompt_scale=0.05, seed=3)
        with PatchBundle(action="NATIVE_STEP", chosen="native",
                         reason="forced_test_s1",
                         guard_stats=[1.0, 0.5]) as pb:
            final, _, _, _, pre, post, action = ru._controller_forward(
                model, x, native, scores, centers, raw, state)
        g, d = recompute_grad_and_direction(model, x[native], raw[native], pre)
        step = CFG.adam_lr * d
        p_norm = float(torch.linalg.vector_norm(pre.float()))
        s_norm = float(torch.linalg.vector_norm(step.float()))
        limit = CFG.trust_radius * p_norm
        self.assertGreater(s_norm, limit, "S1 must actually bind in this scenario")
        trace = state.update_trace[-1]
        self.assertTrue(trace["s1_fired"])
        self.assertFalse(trace["s2_fired"])
        self.assertEqual(action, "NATIVE_STEP")
        assert_close(self, post, pre + step * (limit / s_norm), atol=1e-7,
                     rtol=1e-6, msg="S1 clip to equality")
        self.assertAlmostEqual(float(torch.linalg.vector_norm((post - pre).float())),
                               limit, places=5)
        # guard-installed candidate: optimizer rebuilt, no step taken
        self.assertEqual(len(model.optimizer.state), 0)
        self.assertEqual(state.step_counts["real_backward"], 0)
        # EMA fed post-candidate stats on W* (guard-path semantics)
        self.assertEqual(len(model.update_stats_calls), 1)
        cand_mean, cand_std = ru._prompted_stats(model, post, x[native])
        assert_close(self, model.update_stats_calls[0][0], cand_mean, atol=1e-6,
                     msg="guard-path EMA mean")
        self.assertTrue(all(r["value_equal"] for r in pb.mutation_records))

    def test_s2_halving_then_accept_exact(self):
        model, x, raw, scores, native, centers, p0, state = make_scenario(
            self.device, prompt_scale=2.0, seed=4)
        with PatchBundle(action="NATIVE_STEP", chosen="native",
                         reason="forced_test_s2_accept",
                         guard_stats=[1.0, 1.5, 0.9]) as pb:
            final, _, _, _, pre, post, action = ru._controller_forward(
                model, x, native, scores, centers, raw, state)
        _, d = recompute_grad_and_direction(model, x[native], raw[native], pre)
        full_step = CFG.adam_lr * d
        trace = state.update_trace[-1]
        self.assertEqual(action, "NATIVE_STEP")
        self.assertTrue(trace["s2_fired"])
        self.assertFalse(trace["s1_fired"])
        assert_close(self, post, pre + full_step / 2.0, atol=2e-6, rtol=1e-5,
                     msg="S2 halved step")
        self.assertEqual(len(pb.guard_calls), 3)
        # loss_adapt passthrough consumed a real forward after the queue emptied
        self.assertEqual(state.step_counts["real_backward"], 0)
        self.assertEqual(len(model.optimizer.state), 0)
        self.assertEqual(len(model.update_stats_calls), 1)
        self.assertTrue(all(r["value_equal"] for r in pb.mutation_records))

    def test_s2_double_violation_abstain_freezes_prompt(self):
        model, x, raw, scores, native, centers, p0, state = make_scenario(
            self.device, prompt_scale=2.0, seed=5)
        with PatchBundle(action="NATIVE_STEP", chosen="native",
                         reason="forced_test_s2_fail",
                         guard_stats=[1.0, 1.5, 1.2]) as pb:
            final, _, _, _, pre, post, action = ru._controller_forward(
                model, x, native, scores, centers, raw, state)
        trace = state.update_trace[-1]
        self.assertEqual(action, "ABSTAIN")
        self.assertEqual(trace["reason"], "source_anchor_failed")
        self.assertTrue(trace["s2_fired"])
        self.assertTrue(torch.equal(post, pre))
        self.assertTrue(torch.equal(model.model.prompts.detach(), pre))
        self.assertEqual(len(model.update_stats_calls), 0)
        self.assertEqual(state.step_counts["real_backward"], 0)
        # both branches under the unchanged prompt
        model.model.eval()
        with torch.no_grad():
            expect_id = model.model(x[native])
            expect_ood = model.model(x[~native])
        assert_close(self, final[native], expect_id, atol=1e-6, msg="abstain ID")
        assert_close(self, final[~native], expect_ood, atol=1e-6, msg="abstain OOD")
        self.assertTrue(all(r["value_equal"] for r in pb.mutation_records))

    def test_abstain_no_update_and_preview_non_mutation(self):
        model, x, raw, scores, native, centers, p0, state = make_scenario(
            self.device, prompt_scale=2.0, seed=6)
        with PatchBundle(action="ABSTAIN", chosen=None,
                         reason="forced_test_abstain") as pb:
            final, _, _, _, pre, post, action = ru._controller_forward(
                model, x, native, scores, centers, raw, state)
        self.assertEqual(action, "ABSTAIN")
        self.assertTrue(torch.equal(post, pre))
        self.assertEqual(len(model.update_stats_calls), 0)
        self.assertEqual(state.step_counts["real_backward"], 0)
        # every candidate-preview forward restored the live prompt value and object
        self.assertGreaterEqual(len(pb.mutation_records), 5)
        for rec in pb.mutation_records:
            self.assertTrue(rec["value_equal"], "live prompt mutated by preview")
            self.assertTrue(rec["object_restored"])
            self.assertTrue(rec["requires_grad"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
