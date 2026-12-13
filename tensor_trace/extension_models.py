#!/usr/bin/env python3
"""Prespecified five-mode 1024-dimensional effective-dimension operators."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.datasets import load_digits
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fisher_models import dataset
from fisher_final_models import load_final

ROOT = Path(__file__).resolve().parent
TASKS = [(name, seed) for name in ("bean4", "letter4", "vehicle4") for seed in (100, 101, 102)]
TASKS += [("steel4", seed) for seed in (123, 124, 125)]
TASKS += [("landsat4", 123)] + [("digits4", seed) for seed in (201, 202, 203)]


def get_data(task):
    if task in ("steel4", "landsat4"):
        return load_final(task)
    if task == "digits4":
        digits = load_digits()
        keep = digits.target < 4
        return (digits.data[keep], digits.target[keep]), None
    return dataset(task), None


def create(task, seed, target):
    path = target / f"{task}__{seed}.npz"
    if path.exists():
        print("cached", path.name, flush=True)
        return
    (x, y), split = get_data(task)
    train, test = (train_test_split(np.arange(len(y)), test_size=.3, random_state=seed, stratify=y)
                   if split is None else split)
    raw_scale = StandardScaler().fit(x[train])
    train_raw, test_raw = raw_scale.transform(x[train]), raw_scale.transform(x[test])
    rff = RBFSampler(gamma=1.0 / x.shape[1], n_components=256, random_state=7315)
    feat_train, feat_test = rff.fit_transform(train_raw), rff.transform(test_raw)
    scale = StandardScaler().fit(feat_train)
    feat_train, feat_test = scale.transform(feat_train), scale.transform(feat_test)
    classifier = LogisticRegression(C=1., solver="lbfgs", tol=1e-7, max_iter=4000, random_state=seed)
    classifier.fit(feat_train, y[train])
    iterations = int(classifier.n_iter_.max())
    if iterations >= 4000:
        raise RuntimeError(f"Optimizer reached iteration limit for {task} seed {seed}")
    probability = classifier.predict_proba(feat_train)
    if probability.shape[1] != 4:
        raise RuntimeError(f"Expected exactly four classes in {task}")
    h = np.empty((4, 256, 4, 256))
    for a in range(4):
        for b in range(a, 4):
            c = probability[:, a] * ((a == b) - probability[:, b])
            block = feat_train.T @ (feat_train * c[:, None]) / len(train)
            h[a, :, b, :] = block
            h[b, :, a, :] = block.T
    h = h.reshape(1024, 1024)
    h = (h + h.T) / 2
    h.flat[::1025] += .001
    eigenvalues, vectors = np.linalg.eigh(h)
    if eigenvalues[0] < -1e-8:
        raise RuntimeError(f"Unexpected negative eigenvalue for {task}: {eigenvalues[0]}")
    effective = (vectors * (eigenvalues / (eigenvalues + .1))) @ vectors.T
    effective = (effective + effective.T) / 2
    metadata = {"task": task, "split_seed": seed, "n_train": len(train), "n_test": len(test),
                "raw_features": x.shape[1], "feature_count": 256, "rff_seed": 7315,
                "gamma": 1.0 / x.shape[1], "classifier_C": 1., "optimizer_iterations": iterations,
                "optimizer_tolerance": 1e-7, "ridge": .001, "shift": .1,
                "heldout_accuracy": float(accuracy_score(y[test], classifier.predict(feat_test))),
                "heldout_log_loss": float(log_loss(y[test], classifier.predict_proba(feat_test), labels=classifier.classes_)),
                "trace": float(np.trace(effective)), "smallest_hessian_eigenvalue": float(eigenvalues[0]),
                "partition": "official" if split is not None else "stratified 70/30"}
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, operator=effective, features=feat_train, probabilities=probability,
             metadata=json.dumps(metadata, sort_keys=True))
    temp.replace(path)
    print("completed", path.name, "accuracy", round(metadata["heldout_accuracy"], 4),
          "iterations", iterations, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    files = [ROOT / "extension_models.py", ROOT / "fisher_models.py", ROOT / "fisher_final_models.py",
             ROOT / "EXTENSION_PROTOCOL.md"] + sorted((ROOT / "data").glob("*.zip")) + sorted((ROOT / "data/final").glob("*.zip"))
    manifest = {"sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                "tasks": TASKS, "feature_count": 256, "rff_seed": 7315}
    mf = target / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != json.loads(json.dumps(manifest)):
        raise SystemExit("Manifest mismatch; choose a different model directory")
    mf.write_text(json.dumps(manifest, indent=2) + "\n")
    Parallel(n_jobs=args.jobs)(delayed(create)(task, seed, target) for task, seed in TASKS)
    print("Completed", len(TASKS), "models", flush=True)


if __name__ == "__main__":
    main()
