import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from imagenet.method import doco
from .runtime import load_boundary_state, save_boundary_state


class _SourceDataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return torch.tensor([index + 1.0, index + 2.0]), 0


class _TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(2, 3, bias=False)
        nn.init.constant_(self.head.weight, 0.1)

    def forward_head(self, features):
        return self.head(features[:, 0])


class _TinyPromptModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = _TinyViT()
        self.prompts = nn.Parameter(torch.zeros(1, 1, 2))

    def forward_raw_features(self, x):
        return x.unsqueeze(1)

    def forward_features(self, x):
        return (x + self.prompts[:, 0]).unsqueeze(1)

    def forward(self, x):
        return self.vit.forward_head(self.forward_features(x))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for device regression coverage")
class DocoDeviceRegressionTests(unittest.TestCase):
    def _build_model(self):
        model = _TinyPromptModel().cuda()
        optimizer = torch.optim.AdamW([model.prompts], lr=0.1)
        wrapper = doco.DOCO(model, optimizer, warmup_step=1, reg_beta=0.5, lr=0.1)
        wrapper._predict_id_mask = lambda scores, device, eligibility=None: torch.ones(
            scores.shape[0], device=device, dtype=torch.bool,
        )
        return wrapper

    def _assert_finite_result(self, result):
        self.assertIsInstance(result, tuple)
        self.assertTrue(torch.isfinite(result[3]).all())
        self.assertTrue(torch.isfinite(result[0]).all())

    def test_cpu_prompt_snapshots_survive_gpu_adaptation_and_restore(self):
        wrapper = self._build_model()
        with mock.patch.object(doco, "ImageNet", return_value=_SourceDataset()), \
             mock.patch.object(doco.timm.data, "resolve_model_data_config", return_value={}), \
             mock.patch.object(doco.timm.data, "create_transform", return_value=lambda image: image):
            wrapper.obtain_src_stat("unused", num_samples=4)

        self.assertEqual(wrapper.train_info[0].device.type, "cuda")
        batch = torch.tensor([[2.0, 3.0], [3.0, 5.0], [5.0, 8.0], [7.0, 11.0]], device="cuda")

        # First call bootstraps a prompt; the second refines it and updates CPU snapshots.
        self._assert_finite_result(wrapper(batch))
        self.assertTrue(all(value.device.type == "cpu" for value in wrapper.adapted_prompt_stats))
        self._assert_finite_result(wrapper(batch + 1))
        self.assertTrue(all(value.device.type == "cpu" for value in wrapper.adapted_prompt_stats))

        with tempfile.TemporaryDirectory() as root:
            path = f"{root}/boundary.pt"
            saved = save_boundary_state(path, wrapper, 1, {}, compact=False)
            wrapper.adapted_prompt_stats = None
            load_boundary_state(path, wrapper, 1, saved["protocol_version"])

        self.assertTrue(all(value.device.type == "cpu" for value in wrapper.adapted_prompt_stats))
        # This refine/update follows a CPU-mapped state restore, the original failure boundary.
        self._assert_finite_result(wrapper(batch + 2))
        self.assertTrue(all(value.device.type == "cpu" for value in wrapper.adapted_prompt_stats))


if __name__ == "__main__":
    unittest.main()
