#!/usr/bin/env python3
"""Matrix-free CG application checks for the five-mode operator extension."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.linalg import LinearOperator, cg
from extension_evaluate import array_probe, tensor_rows

ROOT = Path(__file__).resolve().parent
CASES = ("bean4__100", "letter4__100", "vehicle4__100", "steel4__123", "landsat4__123", "digits4__201")


def validate(model):
    with np.load(model) as data:
        a, x, p = data["operator"], data["features"], data["probabilities"]
        metadata = json.loads(str(data["metadata"]))
    def hessian(v):
        scores = x @ v.reshape(4, 256).T
        weighted = p * (scores - (p * scores).sum(axis=1)[:, None])
        return (weighted.T @ x / len(x)).ravel() + .001 * v
    shifted = LinearOperator((1024, 1024), matvec=lambda z: hessian(z) + .1 * z, dtype=float)
    seed = int.from_bytes(hashlib.sha256(model.name.encode()).digest()[:4], "big")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 458231]))
    iid = tensor_rows(rng.choice(np.array([-1., 1.]), size=(4, 5, 4)))
    oa = array_probe(rng, 16)[:4]
    result = []
    for method, probes in (("iid", iid), ("array", oa)):
        for number, z in enumerate(probes):
            iterations = [0]
            def callback(_):
                iterations[0] += 1
            sol, info = cg(shifted, z, rtol=1e-9, atol=0., maxiter=1000, callback=callback)
            if info != 0:
                raise RuntimeError(f"CG failed on {model.name}: {info}")
            actual, ref = z - .1 * sol, a @ z
            error = float(np.linalg.norm(actual - ref) / max(np.linalg.norm(ref), 1e-15))
            result.append({"task": metadata["task"], "split_seed": metadata["split_seed"],
                           "method": method, "probe": number, "iterations": iterations[0],
                           "relative_operator_error": error})
    print("checked", model.name, flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; choose a new output path")
    models = [args.models / f"{x}.npz" for x in CASES]
    if not all(x.exists() for x in models):
        raise FileNotFoundError("Missing prespecified source model")
    results = Parallel(n_jobs=args.jobs)(delayed(validate)(model) for model in models)
    df = pd.DataFrame(row for result in results for row in result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    manifest = {"models_sha256": {m.name: hashlib.sha256(m.read_bytes()).hexdigest() for m in models},
                "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (Path(__file__), ROOT / "extension_evaluate.py", ROOT / "general_oa.py")},
                "cg_rtol": 1e-9, "maxiter": 1000}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved", len(df), "checks; max relative error", df.relative_operator_error.max())


if __name__ == "__main__":
    main()
