import random
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from .protocol import CORRUPTIONS, EXPECTED_EVALUATED_ID, EXPECTED_EVALUATED_OOD, EXPECTED_SAMPLES, h_score, paths_hash
from .runtime import (
    save_boundary_state, load_boundary_state, write_domain_artifacts,
    validate_domain_complete, write_stream_complete, validate_stream_complete,
)
from .artifacts import require_free_space


class _Optimizer:
    def __init__(self, prompt):
        self.prompt = prompt
        self.state_dict_value = 0

    def state_dict(self):
        return {"step": self.state_dict_value, "param_id": id(self.prompt)}

    def load_state_dict(self, state):
        self.state_dict_value = int(state["step"])


class _BoundaryModel:
    def __init__(self):
        self.prompt = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        self.optimizer = _Optimizer(self.prompt)
        self.model_state = {"prompts": self.prompt.detach().clone()}
        self.optimizer_state = self.optimizer.state_dict()
        self.adapted_prompt_stats = [torch.tensor([1.0]), torch.tensor([2.0]), self.prompt.detach().clone()]
        self.ood_scores_pool = deque([0.1, 0.2, 0.3], maxlen=512)
        self.train_info = (torch.full((4,), 3.0), torch.full((4,), 4.0))

    def state_dict(self):
        return {"model.prompts": self.prompt.detach().clone()}

    def load_state_dict(self, state, strict=True):
        with torch.no_grad():
            self.prompt.copy_(state["model.prompts"])


def _arrays(paths):
    return {
        "logits": np.zeros((EXPECTED_SAMPLES, 1000), dtype=np.float32),
        "labels": np.asarray([0] * EXPECTED_EVALUATED_ID + [-1] * EXPECTED_EVALUATED_OOD, dtype=np.int64),
        "preds": np.zeros(EXPECTED_SAMPLES, dtype=np.int64),
        "native_routing_mask": np.zeros(EXPECTED_SAMPLES, dtype=np.int8),
        "score_ent": np.zeros(EXPECTED_SAMPLES, dtype=np.float32),
        "paths": np.asarray(paths, dtype=np.str_),
    }


def _metrics(arm="A0", corruption="gaussian_noise"):
    return {
        "arm": arm, "stream": "places365", "corruption": corruption,
        "acc": 0.5, "auc": 0.75, "h": h_score(0.5, 0.75),
        "known_total": EXPECTED_EVALUATED_ID, "unknown_total": EXPECTED_EVALUATED_OOD,
        "n_samples": EXPECTED_SAMPLES, "batches": 156,
        "sample_id_sha256": paths_hash([f"p{i}" for i in range(EXPECTED_SAMPLES)]),
    }


class CheckpointResumeTests(unittest.TestCase):
    META = {"checkpoint_sha256": "checkpoint", "initial_state_sha256": "initial"}

    def test_boundary_restore_is_exact(self):
        model = _BoundaryModel()
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state.pt"
            saved = save_boundary_state(path, model, 4, {**self.META, "stream": "places365"})
            expected_rng = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            }
            model.prompt.data.add_(100)
            model.optimizer.state_dict_value = 999
            model.ood_scores_pool.clear()
            model.adapted_prompt_stats = None
            random.seed(999)
            np.random.seed(999)
            torch.manual_seed(999)

            restored = load_boundary_state(
                path, model, 4, saved["protocol_version"], "checkpoint", "initial",
            )
            self.assertEqual(int(restored["completed_domain_index"]), 4)
            torch.testing.assert_close(model.prompt, torch.arange(6, dtype=torch.float32).reshape(2, 3))
            self.assertEqual(model.optimizer.state_dict_value, 0)
            self.assertEqual(list(model.ood_scores_pool), [0.1, 0.2, 0.3])
            self.assertIsNotNone(model.adapted_prompt_stats)
            torch.testing.assert_close(model.model_state["prompts"], torch.arange(6, dtype=torch.float32).reshape(2, 3))
            self.assertEqual(random.getstate(), expected_rng["python"])
            np.testing.assert_array_equal(np.random.get_state()[1], expected_rng["numpy"][1])
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng["torch"]))

    def test_wrong_index_or_protocol_is_rejected(self):
        model = _BoundaryModel()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state.pt"
            saved = save_boundary_state(path, model, 0, self.META)
            with self.assertRaisesRegex(RuntimeError, "index mismatch"):
                load_boundary_state(path, model, 1, saved["protocol_version"], "checkpoint", "initial")
            with self.assertRaisesRegex(RuntimeError, "protocol mismatch"):
                load_boundary_state(path, model, 0, "wrong", "checkpoint", "initial")

    def test_legacy_v1_restore_remains_supported(self):
        model = _BoundaryModel()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "legacy.pt"
            save_boundary_state(path, model, 0, {}, compact=False)
            model.prompt.data.add_(100)
            load_boundary_state(path, model, 0, "doco-table1-a0-p1-v1")
            torch.testing.assert_close(model.prompt, torch.arange(6, dtype=torch.float32).reshape(2, 3))

    def test_compact_rejects_non_prompt_mutation_and_identity_mismatch(self):
        model = _BoundaryModel()
        model.model_state["other"] = torch.tensor([0.0])
        original = model.state_dict
        model.state_dict = lambda: {**original(), "model.other": torch.tensor([1.0])}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state.pt"
            with self.assertRaisesRegex(RuntimeError, "non-prompt"):
                save_boundary_state(path, model, 0, self.META)

            model.state_dict = original
            save_boundary_state(path, model, 0, self.META)
            with self.assertRaisesRegex(RuntimeError, "checkpoint identity"):
                load_boundary_state(path, model, 0, "doco-table1-a0-p1-v1", "wrong", "initial")


class AtomicDomainTests(unittest.TestCase):
    def _write_domain(self, root, index, corruption, corrupt_hash=False):
        directory = Path(root) / "domains" / f"{index:02d}_{corruption}"
        state = Path(root) / f"_tmp_{index}.pt"
        torch.save({"index": index}, state)
        marker = write_domain_artifacts(
            directory, _metrics(corruption=corruption), _arrays([f"p{i}" for i in range(EXPECTED_SAMPLES)]),
            {}, state, "protocol", "A0", "places365", index, corruption,
        )
        state.unlink(missing_ok=True)
        if corrupt_hash:
            with (directory / "samples.npz").open("ab") as handle:
                handle.write(b"corruption")
        return directory

    def test_partial_domain_never_validates_complete(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "domains" / "00_gaussian_noise"
            directory.mkdir(parents=True)
            (directory / "metrics.json").write_text("{}", encoding="utf-8")
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", "protocol")
            self.assertFalse(ok)
            self.assertIn("missing COMPLETE.json", detail)

    def test_completion_marker_detects_artifact_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            directory = self._write_domain(root, 0, "gaussian_noise", corrupt_hash=True)
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", "protocol")
            self.assertFalse(ok)
            self.assertIn("hash mismatch samples.npz", detail)

    def test_completion_marker_requires_all_artifacts(self):
        import json
        with tempfile.TemporaryDirectory() as root:
            directory = self._write_domain(root, 0, "gaussian_noise")
            marker_path = directory / "COMPLETE.json"
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            del marker["artifacts"]["boundary_state.pt"]
            marker_path.write_text(json.dumps(marker), encoding="utf-8")
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", "protocol")
            self.assertFalse(ok)
            self.assertIn("artifact set mismatch", detail)

    def test_stream_complete_requires_all_fifteen_in_order(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "INITIAL_STATE.json").write_text("{}", encoding="utf-8")
            for index, corruption in enumerate(CORRUPTIONS):
                self._write_domain(root, index, corruption)
            marker = write_stream_complete(root, "A0", "places365", "protocol")
            self.assertEqual(len(marker["domains"]), 15)
            ok, detail = validate_stream_complete(root, "A0", "places365", "protocol")
            self.assertTrue(ok, detail)
            (root / "domains" / "07_snow" / "COMPLETE.json").unlink()
            ok, detail = validate_stream_complete(root, "A0", "places365", "protocol")
            self.assertFalse(ok)
            self.assertIn("missing COMPLETE.json", detail)

    def test_no_cross_stream_markers(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            places = root / "A0" / "places365"
            textures = root / "A0" / "textures"
            places.mkdir(parents=True)
            textures.mkdir(parents=True)
            (places / "INITIAL_STATE.json").write_text("{}", encoding="utf-8")
            (textures / "INITIAL_STATE.json").write_text("{}", encoding="utf-8")
            for index, corruption in enumerate(CORRUPTIONS):
                self._write_domain(places, index, corruption)
            write_stream_complete(places, "A0", "places365", "protocol")
            ok, _ = validate_stream_complete(places, "A0", "places365", "protocol")
            self.assertTrue(ok)
            ok, detail = validate_stream_complete(textures, "A0", "textures", "protocol")
            self.assertFalse(ok)
            self.assertIn("missing", detail)


class DataLoaderOrderContractTests(unittest.TestCase):
    def test_preflight_emulation_matches_real_dataloader(self):
        from torch.utils.data import DataLoader, Dataset

        from .preflight import emulated_evaluated_indices

        class _Range(Dataset):
            def __len__(self):
                return 10000

            def __getitem__(self, index):
                return index

        generator = torch.Generator()
        generator.manual_seed(1)
        loader = DataLoader(
            _Range(), batch_size=64, shuffle=True, num_workers=0,
            drop_last=True, generator=generator,
        )
        observed = torch.cat([batch for batch in loader]).tolist()
        expected = emulated_evaluated_indices(10000, 1, EXPECTED_SAMPLES)
        self.assertEqual(observed, expected)
        self.assertEqual(sum(index < 5000 for index in observed), EXPECTED_EVALUATED_ID)
        self.assertEqual(sum(index >= 5000 for index in observed), EXPECTED_EVALUATED_OOD)


class DiskSpaceGuardTests(unittest.TestCase):
    def test_space_guard_accepts_threshold_and_rejects_shortfall(self):
        usage = type("Usage", (), {"free": 100})()
        with mock.patch("research_integration.preprocessing_table1.artifacts.shutil.disk_usage", return_value=usage):
            self.assertEqual(require_free_space(Path("missing") / "child", 100), 100)
            with self.assertRaisesRegex(OSError, "Insufficient free space"):
                require_free_space(Path("missing") / "child", 101)


if __name__ == "__main__":
    unittest.main()
