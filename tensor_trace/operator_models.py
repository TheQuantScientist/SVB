#!/usr/bin/env python3
"""Construct fixed spectral matrix-function operators for evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--kind", choices=["effective", "inverse"], default="effective")
    p.add_argument("--shift", type=float, default=0.1)
    a = p.parse_args()
    if a.shift <= 0:
        p.error("shift must be positive")
    paths = sorted(a.models.glob("*.npz"))
    if not paths:
        p.error("no source models")
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = {"kind": a.kind, "shift": a.shift, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "models_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}}
    out = a.output / "manifest.json"
    if out.exists() and json.loads(out.read_text()) != manifest:
        raise SystemExit("Manifest differs; choose a new output directory")
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    for path in paths:
        target = a.output / path.name
        if target.exists():
            print("cached", target.name)
            continue
        with np.load(path) as d:
            h, metadata = d["hessian"], json.loads(str(d["metadata"]))
        eigenvalues, vectors = np.linalg.eigh(h)
        if eigenvalues.min() < -1e-8:
            raise ValueError(f"Hessian is not PSD: {path}")
        transformed = eigenvalues / (eigenvalues + a.shift) if a.kind == "effective" else 1 / (eigenvalues + a.shift)
        matrix = (vectors * transformed[None, :]) @ vectors.T
        matrix = (matrix + matrix.T) / 2
        metadata.update({"target_operator": a.kind, "spectral_shift": a.shift, "source_hessian": path.name,
                         "trace": float(np.trace(matrix)), "minimum_eigenvalue": float(eigenvalues.min())})
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, hessian=matrix, metadata=json.dumps(metadata))
        temp.replace(target)
        print("built", target.name, "trace", metadata["trace"], flush=True)


if __name__ == "__main__":
    main()
