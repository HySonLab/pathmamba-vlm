"""WSI feature loading from CSV or HDF5 files."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch


def load_wsi_features(
    path: str,
    sample_num: Optional[int] = None,
    feat_dim: int = 512,
    include_coords: bool = False,
):
    """
    Load pre-extracted WSI patch features.

    Supports:
      - .csv  (feat_dim columns, one row per patch; last column may be a string label)
      - .h5   (dataset key 'features', shape [N, feat_dim])
      - .pt   (torch tensor [N, feat_dim])

    Returns [N, feat_dim] float32 tensor by default.
    If include_coords=True and the file is a CSV with a 'patch_name' column
    (values like '1024_2048.jpeg'), returns (feats, coords) where coords is
    [N, 2] float32. coords is None when patch_name is absent or file is non-CSV.
    """
    ext = os.path.splitext(path)[1].lower()
    coords = None

    if ext == ".csv":
        import pandas as pd

        df = pd.read_csv(path, header=0)
        if include_coords and "patch_name" in df.columns:

            def _parse(name: str):
                stem = os.path.splitext(name)[0]  # "1024_2048"
                x, y = stem.split("_")
                return float(x), float(y)

            coords = torch.tensor(
                [_parse(n) for n in df["patch_name"]], dtype=torch.float32
            )  # [N, 2]
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][
            :feat_dim
        ]
        arr = df[numeric_cols].values.astype(np.float32)

    elif ext in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "r") as f:
            arr = f["features"][:]  # [N, D]
        arr = arr.astype(np.float32)

    elif ext == ".pt":
        arr = torch.load(path, map_location="cpu")
        if isinstance(arr, torch.Tensor):
            arr = arr.float().numpy()

    else:
        raise ValueError(f"Unsupported feature file format: {ext}")

    N = arr.shape[0]
    if sample_num is not None and N > sample_num:
        indices = np.round(np.linspace(0, N - 1, sample_num)).astype(int)
        arr = arr[indices]
        if coords is not None:
            coords = coords[indices]

    feats = torch.from_numpy(arr)  # [N, feat_dim]
    if include_coords:
        return feats, coords
    return feats
