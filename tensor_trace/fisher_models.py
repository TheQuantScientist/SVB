#!/usr/bin/env python3
"""Construct trained multiclass softmax Hessians from public datasets."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from tensor_study import N, PARENT, load_data

ROOT = Path(__file__).resolve().parent
TASKS = ("digits4", "iris3", "wine3", "wine_red4", "wine_white4", "letter4", "bean4", "vehicle4")


def dataset(task):
    if task == "digits4":
        data = load_digits()
        keep = data.target < 4
        return data.data[keep], data.target[keep]
    if task in ("iris3", "wine3"):
        data = load_iris() if task == "iris3" else load_wine()
        return data.data, data.target
    if task in ("wine_red4", "wine_white4"):
        x, y, _ = load_data(task[:-1], seed=0, n_synthetic=5000)
        # Predetermined ordinal bins: <=4, 5, 6, >=7.
        return x, np.digitize(y, [5, 6, 7])
    if task in ("letter4", "bean4", "vehicle4"):
        file = ROOT / "data" / {"letter4": "letter.zip", "bean4": "bean.zip", "vehicle4": "vehicle.zip"}[task]
        if not file.exists():
            raise FileNotFoundError(f"Missing {file}; run download_fisher_data.py")
        with zipfile.ZipFile(file) as archive:
            if task == "letter4":
                table = pd.read_csv(io.BytesIO(archive.read("letter-recognition.data")), header=None)
                table = table[table.iloc[:, 0].isin(["A", "B", "C", "D"])]
                labels = pd.Categorical(table.iloc[:, 0], categories=["A", "B", "C", "D"]).codes
                return table.iloc[:, 1:].to_numpy(dtype=float), labels
            if task == "bean4":
                table = pd.read_excel(io.BytesIO(archive.read("DryBeanDataset/Dry_Bean_Dataset.xlsx")))
                classes = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON"]
                table = table[table.iloc[:, -1].isin(classes)]
                labels = pd.Categorical(table.iloc[:, -1], categories=classes).codes
                return table.iloc[:, :-1].to_numpy(dtype=float), labels
            files = sorted(n for n in archive.namelist() if n.endswith(".dat"))
            if len(files) != 9:
                raise ValueError("Expected all nine vehicle dataset partitions")
            table = pd.concat([pd.read_csv(io.BytesIO(archive.read(n)), sep=r"\s+", header=None) for n in files], ignore_index=True)
            classes = ["bus", "opel", "saab", "van"]
            labels = pd.Categorical(table.iloc[:, -1], categories=classes).codes
            if np.any(labels < 0):
                raise ValueError("Unexpected vehicle labels")
            return table.iloc[:, :-1].to_numpy(dtype=float), labels
    raise ValueError(task)


def fit_model(task, seed, data_override=None, split_override=None):
    x, y = dataset(task) if data_override is None else data_override
    if split_override is None:
        train, test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
    else:
        train, test = split_override
        if set(train) & set(test) or len(train) + len(test) != len(y):
            raise ValueError("Invalid explicit train/test partition")
    x_train, x_test = x[train], x[test]
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    if task != "digits4":
        poly = PolynomialFeatures(degree=2, include_bias=False)
        x_train = poly.fit_transform(x_train)
        x_test = poly.transform(x_test)
        scaler = StandardScaler().fit(x_train)
        x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
        if x_train.shape[1] > 64:
            pca = PCA(n_components=64, svd_solver="full").fit(x_train)
            x_train, x_test = pca.transform(x_train), pca.transform(x_test)
    if x_train.shape[1] < 64:
        x_train = np.pad(x_train, ((0, 0), (0, 64 - x_train.shape[1])))
        x_test = np.pad(x_test, ((0, 0), (0, 64 - x_test.shape[1])))
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=4000, tol=1e-7, random_state=seed)
    classifier.fit(x_train, y[train])
    if classifier.n_iter_.max() >= classifier.max_iter:
        raise RuntimeError(f"Optimizer did not converge for {task}, split {seed}")
    probability = classifier.predict_proba(x_train)
    if probability.shape[1] > 4:
        raise ValueError("At most four classes supported")
    prob4 = np.pad(probability, ((0, 0), (0, 4 - probability.shape[1])))
    # Hessian of mean softmax cross entropy with respect to a 4 x 64 weight matrix.
    # When fewer than four classes exist, the unused fourth row has zero data curvature.
    cov = np.eye(4)[None, :, :] * prob4[:, :, None] - prob4[:, :, None] * prob4[:, None, :]
    hessian = np.empty((4, 64, 4, 64))
    for a in range(4):
        for b in range(4):
            hessian[a, :, b, :] = x_train.T @ (x_train * cov[:, a, b, None]) / len(train)
    hessian = hessian.reshape(N, N)
    hessian = (hessian + hessian.T) / 2 + 1e-3 * np.eye(N)
    metadata = {"task": task, "split_seed": seed, "n_train": len(train), "n_test": len(test),
                "classes": [int(v) for v in classifier.classes_], "features": x.shape[1],
                "heldout_accuracy": float(accuracy_score(y[test], classifier.predict(x_test))),
                "heldout_log_loss": float(log_loss(y[test], classifier.predict_proba(x_test), labels=classifier.classes_)),
                "train_accuracy": float(accuracy_score(y[train], classifier.predict(x_train))),
                "iterations": int(classifier.n_iter_.max()), "trace": float(np.trace(hessian)),
                "provenance": "sklearn bundled" if task in ("digits4", "iris3", "wine3") else "UCI zip",
                "unused_padded_classes": int(4 - probability.shape[1]), "ridge": 1e-3}
    return hessian, x_train, prob4, metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    m = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "loader_sha256": hashlib.sha256((PARENT / "study.py").read_bytes()).hexdigest(),
         "archives": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((PARENT / "data").glob("*.zip"))},
         "external_archives": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "data").glob("*.zip"))},
         "tasks": a.tasks, "seeds": a.seeds}
    manifest = a.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != m:
        raise SystemExit("Model manifest differs, choose a new output directory")
    manifest.write_text(json.dumps(m, indent=2) + "\n")
    for task in a.tasks:
        for seed in a.seeds:
            path = a.output / f"{task}__{seed}.npz"
            if path.exists():
                print(f"cached {path.name}", flush=True)
                continue
            h, x, probs, metadata = fit_model(task, seed)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, hessian=h, x=x, probabilities=probs, metadata=json.dumps(metadata))
            temp.replace(path)
            print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
