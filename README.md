# Signed-frame tensor trace estimation

Research code for estimating matrix traces with correlated Kronecker-product Rademacher probes. It includes the signed Hadamard-frame and orthogonal-array estimators, exact interaction-variance calculations, the reported effective-dimension experiments, and unrestricted comparison methods. No manuscript, local environment, raw datasets, fitted matrices, or full experiment checkpoints are included.

The study distinguishes scalar quadratic queries, tensor-input matrix-vector products, and unrestricted matrix-vector products. The one-mode construction has a universal variance non-inferiority identity. The strength-two array cancels low-order components but can amplify higher-order components; it is not uniformly superior. The `reference/` directory contains small per-model summaries, including unfavorable comparator results, for checking a fresh run.

## Setup

The recorded environment used Python 3.12.3 on Linux. Versions in `requirements-lock.txt` are pinned to the environment used for the reported runs. Install them into a new environment:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
cd tensor_trace
python download_fisher_data.py
python download_final_data.py
```

The downloaders retrieve five public UCI archives. The committed manifests contain the SHA-256 hashes of the archives used in the study; the downloaders stop if a downloaded file does not match. The sixth source, scikit-learn's handwritten digits data, is bundled with the pinned scikit-learn version. Downloaded data and generated results are ignored by Git.

Run the mathematical and estimator checks from `tensor_trace/`:

```bash
python sign_tests.py
python general_oa_tests.py
python global_frame_tests.py
python design_weights_tests.py
python walsh_anova_tests.py
python nystrom_tests.py
python exhaustive_sign_audit.py
```

These checks verify small cases and exact identities; they do not reproduce the full experiments below.

## Reproduce the four-mode study

The commands below use the original task/split selections, budgets, and repeat seeds. Set `JOBS` according to available CPU and memory. The experiment scripts limit nested BLAS threads, but several workers still hold dense matrices; start with a conservative value and increase it if resources permit. The full runs can require substantial CPU time and disk space.

```bash
JOBS=4
python holdout_models_snapshot.py --tasks letter4 bean4 vehicle4 --seeds 100 101 102 --output results/fisher_holdout/models
python fisher_final_models.py --output results/fisher_final/models_converged
python operator_models.py --models results/fisher_holdout/models --output results/fisher_holdout/effective --kind effective --shift 0.1
python operator_models.py --models results/fisher_final/models_converged --output results/fisher_final/effective --kind effective --shift 0.1
python effective_exact.py --models results/fisher_holdout/models --operators results/fisher_holdout/effective --output results/fisher_holdout/effective_variances.csv
python effective_exact.py --models results/fisher_final/models_converged --operators results/fisher_final/effective --output results/fisher_final/exact.csv
python global_frame_study.py --models results/fisher_holdout/effective --output results/fisher_holdout/effective_global --repeat-start 50000 --repeats 1000 --budgets 16 32 64 --jobs "$JOBS"
python nystrom_study.py --models results/fisher_holdout/effective --output results/fisher_holdout/effective_nystrom --repeat-start 30000 --repeats 500 --budgets 32 64 128 --jobs "$JOBS"
python fisher_sign_study.py --models results/fisher_final/effective --output results/fisher_final/probes --repeat-start 60000 --repeats 1000 --budgets 32 64 128 --jobs "$JOBS"
python global_frame_study.py --models results/fisher_final/effective --output results/fisher_final/global --repeat-start 70000 --repeats 1000 --budgets 32 64 128 --jobs "$JOBS"
python nystrom_study.py --models results/fisher_final/effective --output results/fisher_final/nystrom --repeat-start 80000 --repeats 500 --budgets 32 64 128 --jobs "$JOBS"
python nystrom_allocations.py --models results/fisher_holdout/effective --output results/fisher_holdout/effective_allocations --repeat-start 40000 --repeats 500 --jobs "$JOBS"
python nystrom_allocations.py --models results/fisher_final/effective --output results/fisher_final/allocations --repeat-start 90000 --repeats 500 --jobs "$JOBS"
python layout_sensitivity.py --models results/fisher_holdout/effective results/fisher_final/effective --output results/layout_sensitivity.csv --jobs "$JOBS"
python general_oa_experiment.py --batches 500 --batch-size 100 --jobs "$JOBS" --output results/general_oa_50000.csv
python effective_cg_check.py --models results/fisher_holdout/models --operators results/fisher_holdout/effective --split 100 --output results/fisher_holdout/cg_checks.csv
python effective_cg_check.py --models results/fisher_final/models_converged --operators results/fisher_final/effective --split 123 --output results/fisher_final/cg_checks.csv
python paper_tables.py
python audit_extended.py --results results/fisher_holdout/effective_nystrom --models results/fisher_holdout/effective
python audit_extended.py --results results/fisher_final/nystrom --models results/fisher_final/effective
```

`paper_tables.py` writes `results/manuscript_per_model.csv` and related summaries; compare the former with `../reference/four_mode_per_model.csv`. The holdout fitting script is the archived source from the initial three-source run, placed in the source directory so its data paths work. The root `study.py` is a slim compatibility loader extracted from the original parent project: it preserves the loader functions used by the tensor code, but its file hash differs from the original parent source. Other released tensor scripts retain their original content. A fresh run produces new manifests and model files; it cannot be used to validate the original checkpoint hashes without the original checkpoints.

## Reproduce the five-mode study

Using the same downloaded data, from `tensor_trace/`:

```bash
JOBS=4
python extension_models.py --jobs "$JOBS" --output results/five_mode/models
python extension_evaluate.py --models results/five_mode/models --output results/five_mode/evaluation --repeats 128 --jobs "$JOBS"
python extension_cg.py --models results/five_mode/models --output results/five_mode/cg_checks.csv --jobs "$JOBS"
python extension_analyze.py
```

The analyzer expects exactly the paths shown. Compare `results/five_mode/per_model.csv` with `../reference/five_mode_per_model.csv`. The reference files contain fixed-operator results and sampled MSE ratios, not raw samples. Floating-point libraries, hardware, and fitted model convergence can affect regenerated values; compare numerical results with appropriate tolerances rather than expecting byte-identical model files. The digits source was used during earlier development, and repeated splits within a dataset are dependent.

## Reproducibility notes

- The five original UCI sources and digits are restricted to four-class subsets, as documented in `tensor_trace/FINAL_PROTOCOL.md` and `tensor_trace/EXTENSION_PROTOCOL.md`.
- The exact references materialize matrices of dimensions 256 and 1,024. Separate data-level conjugate-gradient checks validate operator applications; the experiments do not establish tensor-format runtime or memory savings.
- Bootstrap uncertainty is conditional on the fitted operators. Hutch++ uses unrestricted full-vector products; equal nominal query counts do not imply equal oracle capabilities or runtime.
- Run manifests include configuration, input hashes, source hashes, and environment information. Use a fresh output directory for any changed configuration. Checkpointed jobs can resume in an unchanged environment; do not run concurrent writers against the same output directory.
- This code-focused repository includes the scripts and small reference summaries, not the original raw checkpoints or trained model archives. Consequently, the original outputs cannot be independently hash-audited from this repository alone; they must be rerun or supplied separately.
