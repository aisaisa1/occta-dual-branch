"""D1 pilot CPU-only tests: registry, per-arm transforms, source pinning, metrics,
FRZ/telemetry controls and runner helpers. No GPU, no dataset reads, no network.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from research_integration.dino_pr import d1_arms as arms
from research_integration.dino_pr import d1_metrics as dm
from research_integration.dino_pr import d1_runner as runner
from research_integration.dino_pr.adapter import PromptDINOv2
from research_integration.dino_pr.loading import build_native_doco
from research_integration.dino_pr.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from .test_adapter import TinyOfficialBackbone
from .test_artifacts_preprocessing import TEMP_ROOT

MANIFEST = {
    "version": 1,
    "samples": [
        {"path": f"img{i}.png", "sample_id": f"s{i}", "label": 0}
        for i in range(4)
    ],
}


def write_manifest_images(root):
    root = Path(root)
    for i in range(4):
        Image.new("RGB", (224, 224), (64, 64, 64)).save(root / f"img{i}.png")
    path = root / "source.json"
    path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    return path


def make_doco(seed=3):
    torch.manual_seed(seed)
    model = PromptDINOv2(TinyOfficialBackbone(), nn.Linear(1536, 1000))
    return build_native_doco(model, (torch.ones(1536), torch.zeros(1536)))


def bake_confident_head(model):
    with torch.no_grad():
        model.vit.head.weight.zero_()
        model.vit.head.bias.zero_()
        model.vit.head.bias[0] = 30


class RegistryTests(unittest.TestCase):
    def test_matrix_matches_plan_section_4_10(self):
        self.assertEqual(set(arms.ARMS),
                         {"V-NAT", "V-NRM", "V-FRZ", "D-NRM", "D-NAT", "D-FRZ"})
        for name, spec in arms.ARMS.items():
            self.assertEqual(spec["env"], "doco" if name.startswith("V-") else "ananc")
            self.assertEqual(spec["backbone"], "native" if name.startswith("V-") else "dinov2")
        self.assertEqual({n for n, s in arms.ARMS.items() if s["frozen"]},
                         {"V-FRZ", "D-FRZ"})
        norms = {n: s["target_norm"] for n, s in arms.ARMS.items()}
        self.assertEqual(norms, {
            "V-NAT": None, "V-NRM": "native05", "V-FRZ": None,
            "D-NRM": "imagenet", "D-NAT": None, "D-FRZ": "imagenet",
        })
        self.assertEqual(runner.ADAPTED,
                         {n for n, s in arms.ARMS.items() if not s["frozen"]})

    def test_spec_rejects_unknown_arm(self):
        with self.assertRaises(ValueError):
            arms.spec("X-NAT")


class TargetTransformTests(unittest.TestCase):
    def test_per_arm_normalization_on_constant_image(self):
        image = Image.new("RGB", (236, 228), (64, 64, 64))  # larger than 224: crop exercised
        p = 64 / 255.0
        for arm in ("V-NAT", "V-FRZ", "D-NAT"):
            out = arms.target_transform(arm)(image)
            self.assertEqual(tuple(out.shape), (3, 224, 224))
            torch.testing.assert_close(out, torch.full((3, 224, 224), p), rtol=0, atol=1e-6)
        out = arms.target_transform("V-NRM")(image)
        torch.testing.assert_close(out, torch.full((3, 224, 224), 2 * p - 1.0),
                                   rtol=0, atol=1e-6)
        for arm in ("D-NRM", "D-FRZ"):
            out = arms.target_transform(arm)(image)
            per_channel = torch.tensor(
                [(p - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
            ).view(3, 1, 1).expand(3, 224, 224)
            torch.testing.assert_close(out, per_channel, rtol=0, atol=1e-6)

    def test_spec_strings_document_plan_columns(self):
        self.assertEqual(arms.target_transform_spec("V-NAT")["normalization"],
                         "none (native)")
        self.assertEqual(arms.target_transform_spec("V-NRM")["normalization"], "0.5/0.5")
        self.assertEqual(arms.target_transform_spec("D-NRM")["normalization"],
                         "ImageNet mean/std")
        self.assertEqual(arms.target_transform_spec("D-NAT")["normalization"],
                         "none (native)")

    def test_install_patches_eval_transform_and_rejects_stamp(self):
        import octta_data  # on sys.path via continual_common (imported by d1_runner)

        original = octta_data._build_eval_transform
        try:
            arms.install_target_transform("D-NRM")
            cfg = SimpleNamespace(MODEL=SimpleNamespace(ADAPTATION="doco"))
            built = octta_data._build_eval_transform(cfg)
            steps = list(built.transforms)
            self.assertIsInstance(steps[0], transforms.CenterCrop)
            self.assertIsInstance(steps[1], transforms.ToTensor)
            self.assertIsInstance(steps[2], transforms.Normalize)
            torch.testing.assert_close(torch.tensor(steps[2].mean),
                                       torch.tensor(IMAGENET_MEAN))
            stamp_cfg = SimpleNamespace(MODEL=SimpleNamespace(ADAPTATION="stamp"))
            with self.assertRaisesRegex(ValueError, "STAMP"):
                octta_data._build_eval_transform(stamp_cfg)

            arms.install_target_transform("V-NAT")
            built_native = octta_data._build_eval_transform(cfg)
            self.assertNotIn(transforms.Normalize,
                             [type(t) for t in built_native.transforms])
        finally:
            octta_data._build_eval_transform = original
        self.assertIs(octta_data._build_eval_transform, original)


class SourceTransformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import timm
        cls.vit = timm.create_model("vit_base_patch16_224", pretrained=False)

    def test_native_source_transform_resolved_from_timm_data_config(self):
        holder = SimpleNamespace(vit=self.vit)
        tf = arms.source_transform("V-NAT", holder)
        out = tf(Image.new("RGB", (224, 224), (10, 120, 250)))
        self.assertEqual(tuple(out.shape), (3, 224, 224))
        gray = tf(Image.new("L", (224, 224), 10))  # manifest has grayscale entries
        self.assertEqual(tuple(gray.shape), (3, 224, 224))
        spec = arms.source_transform_spec("V-NAT", holder)
        self.assertIn("create_transform", spec)
        self.assertIn("mean=", spec)

    def test_dinov2_source_transform_is_d0_locked_normalize(self):
        tf = arms.source_transform("D-NRM", None)
        out = tf(Image.new("RGB", (224, 224), (64, 64, 64)))
        p = 64 / 255.0
        expected = torch.tensor([(p - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
        torch.testing.assert_close(out[:, 0, 0], expected, rtol=0, atol=1e-6)
        self.assertIn("CenterCrop(224)", arms.source_transform_spec("D-NRM", None))


class PinnedSourceStatsTests(unittest.TestCase):
    def test_dinov2_arm_pinned_order_and_evidence(self):
        torch.manual_seed(11)
        model = PromptDINOv2(TinyOfficialBackbone(), nn.Linear(1536, 1000))
        bake_confident_head(model)
        model.train()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            manifest = write_manifest_images(tmp)
            moments, ev = arms.pinned_source_stats(model, "D-NRM", manifest, count=3)
        self.assertEqual(tuple(moments[0].shape), (1536,))
        self.assertTrue(torch.isfinite(moments[0]).all())
        self.assertTrue((moments[0] >= 0).all())
        self.assertEqual(ev["feature_dim"], 1536)
        self.assertEqual(ev["accepted_count"], 3)
        self.assertEqual(ev["candidate_count_examined"], 4)
        self.assertEqual(ev["selected_ids"], ["s0", "s1", "s2"])
        self.assertEqual(len(ev["source_manifest_sha256"]), 64)
        self.assertIn("pinned manifest", ev["candidate_order"])
        self.assertIn("CenterCrop(224)", ev["source_transform"])
        self.assertTrue(model.training)

    def test_native_arm_pinned_moments_in_raw_cls_space(self):
        import timm

        torch.manual_seed(12)
        vit = timm.create_model("vit_base_patch16_224", pretrained=False)
        bake_confident_head(SimpleNamespace(vit=vit))

        class FakePromptViT(nn.Module):
            def __init__(self, vit_):
                super().__init__()
                self.vit = vit_
                self.prompts = nn.Parameter(torch.zeros(8, 768))

            def forward_raw_features(self, x):
                return self.vit.forward_features(x)

        prompt_model = FakePromptViT(vit)
        prompt_model.train()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            manifest = write_manifest_images(tmp)
            moments, ev = arms.pinned_source_stats(prompt_model, "V-NAT", manifest, count=3)
        self.assertEqual(tuple(moments[0].shape), (768,))
        self.assertEqual(ev["feature_dim"], 768)
        self.assertEqual(ev["space"], "raw_cls_768")
        self.assertEqual(ev["selected_ids"], ["s0", "s1", "s2"])
        self.assertIn("create_transform", ev["source_transform"])
        self.assertTrue(prompt_model.training)


class FrozenControlTests(unittest.TestCase):
    def test_source_only_forward_contract(self):
        import continual_common as U

        doco = make_doco()
        arms.install_source_only(doco)
        tel = arms.install_prompt_telemetry(doco)
        capture = U.install_capture(doco)
        counters = U.install_adaptation_counters(doco)

        x = torch.randn(4, 3, 224, 224)
        prompts_before = doco.model.prompts.detach().clone()
        with torch.no_grad():
            out = doco(x)
        logits, loss_raw, loss_new, loss_adapt, id_mask = out
        with torch.no_grad():
            expected = doco.model.vit.forward_head(doco.model.forward_raw_features(x))
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        self.assertEqual(float(loss_raw), 0.0)
        self.assertEqual(float(loss_new), 0.0)
        self.assertEqual(float(loss_adapt), 0.0)
        self.assertEqual(tuple(id_mask.shape), (4,))
        self.assertEqual(id_mask.dtype, torch.bool)
        self.assertEqual(counters, {"bootstrap": 0, "refine": 0})
        self.assertIsNone(doco.adapted_prompt_stats)
        self.assertEqual(tel["grad_norms"], [])
        self.assertEqual(tel["prompt_delta_l2"], [])
        torch.testing.assert_close(doco.model.prompts.detach(), prompts_before,
                                   rtol=0, atol=0)
        self.assertTrue(doco.d1_source_only)
        self.assertGreater(len(doco.ood_scores_pool), 0)
        self.assertEqual(capture["route_src"], ["raw"])
        self.assertEqual(len(capture["max_cos"]), 1)
        self.assertEqual(tuple(capture["max_cos"][0].shape), (4,))
        self.assertIsNone(capture["comp_cls"][0])


class TelemetryTests(unittest.TestCase):
    def test_grad_and_prompt_delta_recorded_through_counters(self):
        import continual_common as U

        doco = make_doco()
        numel = doco.model.prompts.numel()

        def fake_bootstrap(*args, **kwargs):
            opt = doco._build_prompt_optimizer()
            with torch.no_grad():
                doco.model.prompts.grad = torch.ones_like(doco.model.prompts)
            opt.zero_grad()
            with torch.no_grad():
                doco.model.prompts.add_(0.5)
            return None

        def fake_refine(*args, **kwargs):
            opt = doco._build_prompt_optimizer()
            with torch.no_grad():
                doco.model.prompts.grad = 3 * torch.ones_like(doco.model.prompts)
            opt.zero_grad()
            return None

        doco._bootstrap_new_prompt = fake_bootstrap
        doco._refine_existing_prompt = fake_refine
        tel = arms.install_prompt_telemetry(doco)
        counters = U.install_adaptation_counters(doco)

        doco._bootstrap_new_prompt(None, None, None, None)
        doco._refine_existing_prompt(None, None)

        self.assertEqual(counters, {"bootstrap": 1, "refine": 1})
        self.assertEqual(len(tel["grad_norms"]), 2)
        self.assertAlmostEqual(tel["grad_norms"][0], math.sqrt(numel), places=4)
        self.assertAlmostEqual(tel["grad_norms"][1], 3 * math.sqrt(numel), places=4)
        self.assertEqual(len(tel["prompt_delta_l2"]), 2)
        self.assertAlmostEqual(tel["prompt_delta_l2"][0], 0.5 * math.sqrt(numel), places=4)
        self.assertEqual(tel["prompt_delta_l2"][1], 0.0)
        summary = arms.telemetry_summary(tel)
        self.assertEqual(summary["grad_steps"], 2)
        self.assertEqual(summary["adapt_calls"], 2)
        self.assertAlmostEqual(summary["grad_norm_mean"],
                               (math.sqrt(numel) + 3 * math.sqrt(numel)) / 2, places=4)


class MetricsTests(unittest.TestCase):
    def test_ood_scores_closed_forms(self):
        logits = np.array([[10.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        s = dm.ood_scores(logits)
        self.assertEqual(set(s), set(dm.SCORE_NAMES))
        self.assertAlmostEqual(s["maxlogit"][0], 10.0)
        self.assertAlmostEqual(s["maxlogit"][1], 3.0)
        ref_energy0 = 10.0 + math.log1p(2 * math.exp(-10.0))
        self.assertAlmostEqual(s["energy"][0], ref_energy0, places=9)
        msp1 = math.exp(3.0) / (math.exp(1.0) + math.exp(2.0) + math.exp(3.0))
        self.assertAlmostEqual(s["msp"][1], msp1, places=9)
        self.assertLessEqual(s["entropy"][0], 0.0)  # negated entropy
        self.assertGreater(s["entropy"][0], -1e-2)  # near-deterministic row

    def test_output_metrics_exact_acc_auroc_and_h(self):
        labels = np.array([0, 1, 2, 3, 0] + [-1] * 5)
        logits = np.array([
            [5.0, 4.5, 4.5, 4.5],   # label 0, correct
            [4.5, 5.0, 4.5, 4.5],   # label 1, correct
            [4.5, 4.5, 5.0, 4.5],   # label 2, correct
            [5.0, 4.5, 4.5, 4.5],   # label 3, wrong (argmax 0)
            [4.5, 5.0, 4.5, 4.5],   # label 0, wrong (argmax 1)
            [-5.0, -5.0, -5.0, -5.0],
            [-5.0, -5.0, -5.0, -5.0],
            [-5.0, -5.0, -5.0, -5.0],
            [-5.0, -5.0, -5.0, -5.0],
            [-5.0, -5.0, -5.0, -5.0],
        ])
        m = dm.output_metrics(labels, logits)
        self.assertAlmostEqual(m["id_acc"], 0.6)
        self.assertEqual((m["n_id"], m["n_ood"]), (5, 5))
        for name in dm.SCORE_NAMES:
            self.assertEqual(m["auroc"][name], 1.0, msg=name)  # perfectly separated
            ref = 2 * 0.6 / 1.6
            self.assertAlmostEqual(m["h_score"][name], ref, places=9)

    def test_domain_metrics_routing_keys_from_s3_definitions(self):
        rng = np.random.default_rng(0)
        n = 60
        labels = np.where(np.arange(n) < 30, rng.integers(0, 999, n), -1)
        logits = rng.normal(size=(n, 1000))
        result = {
            "labels": labels,
            "logits": logits,
            "id_mask": (rng.random(n) < 0.6).astype(np.int8),
            "max_cos": rng.random(n),
        }
        m = dm.domain_metrics(result)
        self.assertEqual(set(m["routing"]), {
            "n_total", "n_id", "n_ood", "tn", "fp", "fn", "tp",
            "fr_s", "fa_u", "fr_s_rate", "fa_u_rate",
            "balanced_accuracy", "purity", "routing_auroc"})
        self.assertEqual(m["routing"]["n_total"], 60)
        self.assertEqual(m["routing"]["n_id"], 30)
        self.assertIsNotNone(m["routing"]["routing_auroc"])
        self.assertTrue(0.0 <= m["routing"]["routing_auroc"] <= 1.0)
        self.assertEqual(m["output"]["id_acc"],
                         float((logits[:30].argmax(1) == labels[:30]).mean()))

    def test_gate_k5_pass_fail_and_not_evaluable(self):
        v_nat = {"auroc_route": 0.79, "id_acc": 0.80}
        passed = dm.gate_k5({"V-NAT": v_nat,
                             "D-NRM": {"auroc_route": 0.81, "id_acc": 0.795}})
        self.assertEqual(passed["status"], "PASS")
        self.assertAlmostEqual(passed["auroc_route_delta_pp"], 2.0)
        self.assertAlmostEqual(passed["id_acc_delta_pp"], -0.5)
        failed = dm.gate_k5({"V-NAT": v_nat,
                             "D-NRM": {"auroc_route": 0.795, "id_acc": 0.80}})
        self.assertEqual(failed["status"], "FAIL")
        self.assertFalse(failed["auroc_route_pass"])
        acc_failed = dm.gate_k5({"V-NAT": v_nat,
                                 "D-NRM": {"auroc_route": 0.85, "id_acc": 0.78}})
        self.assertEqual(acc_failed["status"], "FAIL")
        self.assertFalse(acc_failed["id_acc_pass"])
        self.assertEqual(dm.gate_k5({"D-NRM": v_nat})["status"], "NOT_EVALUABLE")
        self.assertEqual(dm.gate_k5({"V-NAT": v_nat,
                                     "D-NRM": {"auroc_route": None, "id_acc": 0.9}})["status"],
                         "NOT_EVALUABLE")

    def test_flatten_domain_carries_runtime_columns(self):
        payload = {
            "routing": {"fr_s_rate": 0.1, "fa_u_rate": 0.2, "balanced_accuracy": 0.7,
                        "purity": 0.8, "routing_auroc": 0.9},
            "output": {"id_acc": 0.85, "auroc": {n: 0.9 for n in dm.SCORE_NAMES},
                       "h_score": {n: 0.8 for n in dm.SCORE_NAMES}},
            "runtime": {"run_s": 3.5, "batches": 156},
        }
        row = dm.flatten_domain("D-NRM", "s", 0, "gaussian_noise", payload,
                                runtime=payload["runtime"])
        self.assertEqual(row["runtime_run_s"], 3.5)
        self.assertEqual(row["auroc_out_energy"], 0.9)
        self.assertEqual(row["h_msp"], 0.8)

    def test_aggregate_and_write_outputs_on_synthetic_tree(self):
        def write_run(root, arm, stream_id, route, acc):
            run_dir = Path(root) / arm / stream_id
            run_dir.mkdir(parents=True)
            rng = np.random.default_rng(5)
            labels = np.where(np.arange(40) < 20, rng.integers(0, 99, 40), -1)
            result = {
                "labels": labels,
                "logits": rng.normal(size=(40, 100)),
                "id_mask": (rng.random(40) < 0.5).astype(np.int8),
                "max_cos": rng.random(40),
            }
            domains = []
            for i, corr in enumerate(("gaussian_noise", "shot_noise")):
                payload = dm.domain_metrics(result)
                payload["routing"]["routing_auroc"] = route
                payload["output"]["id_acc"] = acc
                payload["runtime"] = {"run_s": 1.0, "batches": 156,
                                      "n_samples": 9984}
                domain_id = f"dom_{arm}_{stream_id}_{i}"
                (run_dir / f"{domain_id}_metrics.json").write_text(
                    json.dumps(payload), encoding="utf-8")
                domains.append({"domain_id": domain_id, "corruption_index": i,
                                "corruption": corr})
            (run_dir / "stream_complete.json").write_text(json.dumps({
                "arm": arm, "stream_id": stream_id, "status": "complete",
                "n_domains": 2, "domains": domains,
            }), encoding="utf-8")

        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            write_run(tmp, "D-NRM", "imagenet_c_places365", 0.81, 0.80)
            write_run(tmp, "V-NAT", "imagenet_c_places365", 0.79, 0.795)
            summary = dm.aggregate(tmp)
            self.assertEqual(summary["n_runs"], 2)
            self.assertEqual(summary["n_domains"], 4)
            self.assertEqual(summary["arm_macro"]["D-NRM"]["n_streams"], 1)
            self.assertEqual(summary["arm_macro"]["D-NRM"]["auroc_route"], 0.81)
            self.assertEqual(summary["arm_macro"]["D-NRM"]["id_acc"], 0.80)
            self.assertEqual(summary["k5"]["status"], "PASS")
            paired = [p for p in summary["paired"] if p["reading"].startswith("a_PR")]
            self.assertEqual(len(paired), len(dm.AGG_METRICS))
            entry = next(p for p in paired if p["metric"] == "auroc_route")
            self.assertAlmostEqual(entry["delta_pp"], 2.0)
            out = dm.write_outputs(summary, Path(tmp) / "analysis")
            self.assertTrue((out / "summary_metrics.json").exists())
            self.assertTrue((out / "per_domain.csv").exists())
            self.assertTrue((out / "paired_deltas.csv").exists())
            self.assertTrue((out / "k5_gate.json").exists())
            csv_text = (out / "per_domain.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(csv_text), 5)  # header + 4 domain rows
            k5 = json.loads((out / "k5_gate.json").read_text(encoding="utf-8"))
            self.assertEqual(k5["status"], "PASS")


class RunnerHelperTests(unittest.TestCase):
    def test_find_stream_matrix(self):
        imagenet_c = runner.find_stream("imagenet_c_places365")
        self.assertEqual(imagenet_c["benchmark"], "imagenet_c")
        self.assertEqual(imagenet_c["severity"], 5)
        self.assertEqual(len(imagenet_c["corruptions"]), 15)
        laion_c = runner.find_stream("laion_c_places365")
        self.assertEqual(laion_c["benchmark"], "laion_c")
        self.assertEqual(laion_c["severity"], 3)
        self.assertEqual(len(laion_c["corruptions"]), 6)
        with self.assertRaises(SystemExit):
            runner.find_stream("does_not_exist")

    def test_limited_loader_caps_batches_and_length(self):
        batches = [np.full(4, i) for i in range(10)]

        class ListLoader:
            def __iter__(self):
                return iter(batches)

            def __len__(self):
                return len(batches)

        limited = runner.LimitedLoader(ListLoader(), 3)
        got = list(limited)
        self.assertEqual(len(got), 3)
        np.testing.assert_array_equal(got[0], batches[0])
        self.assertEqual(len(limited), 3)
        capped = runner.LimitedLoader(ListLoader(), 99)
        self.assertEqual(len(list(capped)), 10)
        self.assertEqual(len(capped), 10)

    def test_prepare_run_dir_policies(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            fresh = Path(tmp) / "V-NAT" / "streamA"
            path, state = runner.prepare_run_dir(fresh)
            self.assertEqual(state, "new")
            self.assertEqual(path, fresh)
            self.assertTrue(fresh.exists())

            (fresh / "stream_complete.json").write_text("{}", encoding="utf-8")
            path, state = runner.prepare_run_dir(fresh)
            self.assertEqual(state, "complete")
            self.assertEqual(path, fresh)

            broken = Path(tmp) / "V-NAT" / "streamB"
            broken.mkdir(parents=True)
            (broken / "run.log").write_text("partial", encoding="utf-8")
            path, state = runner.prepare_run_dir(broken)
            self.assertEqual(path, broken)  # fresh dir recreated, job runs
            self.assertTrue(state.startswith("fresh_after_preserving_attempt:"))
            moved = Path(state.split(":", 1)[1])
            self.assertTrue(moved.exists())
            self.assertTrue(broken.exists())
            self.assertEqual(moved.parent, Path(tmp) / "_attempts")

            (broken / "run.log").write_text("partial2", encoding="utf-8")
            _, state = runner.prepare_run_dir(broken)
            self.assertIn("__a2", state)

    def test_require_d0_reads_passed_gates(self):
        evidence = runner.require_d0()
        self.assertTrue(evidence["smoke"]["status"].startswith("SMOKE_PASSED"))
        self.assertEqual(evidence["top1_dinov2"]["status"], "K2_PASS")
        self.assertEqual(evidence["preflight"]["status"], "CPU_PREFLIGHT_PASS")
        self.assertEqual(len(evidence["smoke"]["sha256"]), 64)

    def test_baseline_checksums_match_d0_smoke_record(self):
        report = json.loads(
            (runner._D0_DIR / "d0_smoke_001" / "smoke_report.json").read_text(
                encoding="utf-8"))
        self.assertEqual(runner.baseline_hashes(), report["baseline_before"])

    def test_run_job_rejects_wrong_env_before_touching_disk(self):
        args = SimpleNamespace(arm="V-NAT", env_label="ananc")
        with self.assertRaises(SystemExit):
            runner.run_job(args)
        args = SimpleNamespace(arm="D-NRM", env_label="doco")
        with self.assertRaises(SystemExit):
            runner.run_job(args)


if __name__ == "__main__":
    unittest.main()
