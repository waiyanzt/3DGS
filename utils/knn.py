"""Replacement for the `simple-knn` CUDA extension.

The original code calls simple_knn._C.distCUDA2(points) once, at
initialization, to get each SfM point's mean squared distance to its 3
nearest neighbours. That value sets the initial Gaussian scale. It runs once
per training run, so a CPU KD-tree is fast enough (about a second for a few
hundred thousand points) and removes one GPU extension from the HIP port.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree


def distCUDA2(points: torch.Tensor) -> torch.Tensor:
    """Mean squared distance to the 3 nearest neighbours, shape [N], same device as input."""
    pts = points.detach().float().cpu().numpy()
    k = min(4, len(pts))  # the query returns the point itself first
    if k < 2:
        return torch.ones(len(pts), device=points.device)
    dist, _ = cKDTree(pts).query(pts, k=k, workers=-1)
    d2 = np.square(dist[:, 1:]).mean(axis=1).astype(np.float32)
    return torch.from_numpy(d2).to(points.device)
