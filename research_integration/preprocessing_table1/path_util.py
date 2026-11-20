"""Path resolution for the official OCTTA Concat/Subset loader structures."""
from __future__ import annotations

import numpy as np
from torch.utils.data import ConcatDataset, Subset

from robustbench.data import CustomImageFolder
from octta_data import OODImageFolder, RecursiveImageFolderOOD


def get_sample_path(dataset, index):
    if isinstance(dataset, Subset):
        return get_sample_path(dataset.dataset, dataset.indices[index])
    if isinstance(dataset, ConcatDataset):
        dataset_index = int(np.searchsorted(dataset.cumulative_sizes, index, side="right"))
        previous = 0 if dataset_index == 0 else int(dataset.cumulative_sizes[dataset_index - 1])
        return get_sample_path(dataset.datasets[dataset_index], index - previous)
    if isinstance(dataset, CustomImageFolder):
        return dataset.samples[index][0]
    if isinstance(dataset, (OODImageFolder, RecursiveImageFolderOOD)):
        return str(dataset.samples[index])
    raise TypeError(f"Unsupported official dataset type: {type(dataset)}")
