#!/usr/bin/env python3
"""Compatibility data loader extracted from the original parent study.

Used by tensor_trace/tensor_study.py; the primary experiments use UCI inputs
loaded by tensor_trace/fisher_models.py and fisher_final_models.py.
"""
import hashlib
import io
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def synthetic_truth(name, x):
    f = 1.5 * np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 + x[:, 2] - 0.5 * x[:, 3]
    a, b = x[:, 0] > 0, x[:, 1] > 0
    if name == "syn_homoscedastic":
        scale = np.ones(len(x))
    elif name == "syn_additive":
        scale = 0.5 + 0.8 * a + 0.8 * b
    elif name == "syn_interaction":
        scale = 0.5 + 2.5 * (a & b)
    elif name == "syn_shifted":
        # Deliberately difficult: difficulty is unrelated to the groups provided.
        scale = 0.4 + 2.0 * (x[:, 4] > 0)
    else:
        raise ValueError(name)
    return f, scale


def sample_synthetic(name, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    f, scale = synthetic_truth(name, x)
    y = f + scale * rng.standard_t(df=5, size=n) / math.sqrt(5 / 3)
    return x, y


def load_data(name, seed, n_synthetic):
    if name.startswith("syn_"):
        x, y = sample_synthetic(name, n_synthetic, seed + 1024)
        return x, y, {"generator": name, "generator_seed": seed + 1024, "n": n_synthetic}
    archive = {"wine_red": "wine.zip", "wine_white": "wine.zip", "concrete": "concrete.zip", "power": "power.zip", "energy": "energy.zip"}[name]
    path = ROOT / "data" / archive
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run python download_data.py first.")
    blob = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        if name.startswith("wine_"):
            suffix = "winequality-" + name.split("_")[1] + ".csv"
            member = next(s for s in names if s.lower().endswith(suffix))
            df = pd.read_csv(io.BytesIO(z.read(member)), sep=";")
        else:
            suffix = {"concrete": "concrete_data.xls", "power": "folds5x2_pp.xlsx", "energy": "enb2012_data.xlsx"}[name]
            member = next(s for s in names if s.lower().endswith(suffix))
            df = pd.read_excel(io.BytesIO(z.read(member)))
    # Energy has two targets: use heating load (Y1); do not use Y2 as a feature.
    arr = df.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
    x, y = (arr[:, :-2], arr[:, -2]) if name == "energy" else (arr[:, :-1], arr[:, -1])
    # Retain the first row for each exact feature vector, including repeated
    # features with different outcomes. This avoids cross-split feature repeats.
    _, first = np.unique(x, axis=0, return_index=True)
    first = np.sort(first)
    removed = len(arr) - len(first)
    return x[first], y[first], {"archive": archive, "member": member, "sha256": hashlib.sha256(blob).hexdigest(), "duplicate_features_removed": removed, "n": len(first)}
