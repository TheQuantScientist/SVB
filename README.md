<div align="center">

# SVB

### Sharp Variance Bounds for Kronecker Trace Estimation

**Correlated tensor probes · Orthogonal arrays · Reproducible CPU experiments**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](requirements-lock.txt)
![CPU](https://img.shields.io/badge/Compute-CPU-2D7D9A?style=flat-square)
![Methods](https://img.shields.io/badge/Methods-Randomized%20Linear%20Algebra-6E56CF?style=flat-square)
![Scope](https://img.shields.io/badge/Artifact-Research%20Code-3D8B6D?style=flat-square)

[Overview](#overview) · [Quick start](#quick-start) · [Experiments](#reproduce-the-experiments) · [Repository map](#repository-map) · [Reproducibility](#reproducibility-notes)

</div>

---

## Overview

SVB investigates stochastic trace estimation when each probe is a Kronecker product of Rademacher vectors. It provides signed Hadamard-frame and orthogonal-array constructions, exact interaction-variance calculations, and experiments on data-derived effective-dimension operators.

| Construction | What it does | What the analysis establishes |
| :--- | :--- | :--- |
| **One-mode signed frame** | Orthogonalizes one tensor mode within blocks. | Exact finite-block variance identity and non-inferiority to independent tensor signs for every real symmetric matrix. |
| **Strength-two signed array** | Coordinates frame columns across tensor modes. | Exact cancellation of one- and two-mode interactions, with computable higher-order weights and sharp positive-definite examples. |

> [!IMPORTANT]
> The multi-mode array is **not uniformly superior**: higher-order interactions can increase its variance. Comparisons also depend on whether an oracle accepts tensor or unrestricted inputs and whether it returns a scalar or a full vector.

### Reported evaluation

| Operator family | Models | Dimension | Array variance reduction vs. independent tensor signs at 64 queries |
| :--- | ---: | ---: | :--- |
| Four-mode | 13 | 256 | **85.6–97.8%** |
| Five-mode | 16 | 1,024 | **71.6–91.3%** |

These are exact fixed-operator variance comparisons. On the five-mode operators, unrestricted dense signs have lower exact variance on all 16, and Hutch++ has lower sampled MSE on 14 at the nominal budget of 64. The [reference summaries](reference/) include the per-model outcomes.

## Workflow

```mermaid
flowchart LR
    A[Public datasets] --> B[Fit classifiers]
    B --> C[Effective-dimension operators]
    C --> D[Tensor probe designs]
    C --> E[Unrestricted comparators]
    D --> F[Exact interaction variances]
    D --> G[Monte Carlo evaluation]
    E --> G
    F --> H[Per-model summaries]
    G --> H
```

The exact calculations use materialized operators. Separate conjugate-gradient checks validate data-level operator applications.

## Quick start

**Requirements:** Python 3.12, CPU, internet access for the public datasets, and sufficient disk space for generated outputs. The reported runs used Python 3.12.3 on Linux.

```bash
git clone https://github.com/TheQuantScientist/SVB.git
cd SVB
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
cd tensor_trace
python download_fisher_data.py
python download_final_data.py
```

The downloaders verify the five UCI archives against committed SHA-256 manifests. The sixth source, scikit-learn's handwritten digits dataset, is included with the pinned scikit-learn version.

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

> [!NOTE]
> These tests check identities and small cases; reproducing the complete experiments requires the runs below.

## Reproduce the experiments

Set `JOBS` to suit available CPU and memory. Each worker can hold dense matrices, so start conservatively and increase it if resources permit. Full runs require substantial CPU time and disk space. All commands below run from `tensor_trace/` after setup.

<details>
<summary><strong>Four-mode study · 13 fitted operators</strong></summary>

The following commands retain the recorded dataset/split choices, budgets, repetition counts, and random-seed ranges.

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

`paper_tables.py` writes `results/manuscript_per_model.csv` and related summaries. Compare its per-model output with [`reference/four_mode_per_model.csv`](reference/four_mode_per_model.csv). The holdout fitting script is the archived source from the initial three-source run, placed in the source directory so its data paths work.

</details>

<details>
<summary><strong>Five-mode study · 16 fitted operators</strong></summary>

```bash
JOBS=4
python extension_models.py --jobs "$JOBS" --output results/five_mode/models
python extension_evaluate.py --models results/five_mode/models --output results/five_mode/evaluation --repeats 128 --jobs "$JOBS"
python extension_cg.py --models results/five_mode/models --output results/five_mode/cg_checks.csv --jobs "$JOBS"
python extension_analyze.py
```

The analyzer expects exactly these paths. Compare `results/five_mode/per_model.csv` with [`reference/five_mode_per_model.csv`](reference/five_mode_per_model.csv).

</details>

<details>
<summary><strong>What is included in the reference summaries?</strong></summary>

The CSV files contain fixed-operator quantities and per-model sampled MSE ratios, including outcomes that favor comparators. They do not contain raw probe samples, fitted operators, or full checkpoints.

</details>

## Repository map

```text
SVB/
├── README.md                    # Setup and reproduction guide
├── requirements-lock.txt       # Recorded Python environment
├── study.py                     # Compatibility data loader
├── reference/                   # Small per-model result summaries
│   ├── four_mode_per_model.csv
│   └── five_mode_per_model.csv
└── tensor_trace/
    ├── sign_probes.py           # Tensor-sign and signed-array probes
    ├── general_oa.py            # General orthogonal-array construction
    ├── sign_anova.py            # Four-mode interaction moments
    ├── walsh_anova.py           # Walsh-based interaction moments
    ├── *_study.py               # Probe and comparator experiments
    ├── extension_*.py           # Five-mode models, evaluation, and analysis
    ├── *_tests.py               # Mathematical and estimator checks
    ├── data/                    # Pinned manifests; downloaded archives are ignored
    ├── FINAL_PROTOCOL.md
    └── EXTENSION_PROTOCOL.md
```

The root `study.py` is a slim compatibility loader extracted from the original parent project. It preserves the loader functions used by the tensor code, but its file hash differs from the original parent source. Other released tensor scripts retain their original content.

## Reproducibility notes

- The UCI sources and digits are restricted to four-class subsets; see the [four-mode protocol](tensor_trace/FINAL_PROTOCOL.md) and [five-mode protocol](tensor_trace/EXTENSION_PROTOCOL.md). Digits appeared during earlier development, and repeated splits within a source are dependent.
- Fixed-operator bootstrap intervals describe probe randomness conditional on fitted models. Hutch++ receives unrestricted full-vector products, so equal nominal budgets do not imply equal oracle capabilities or runtime.
- The exact calculations materialize matrices of dimensions 256 and 1,024. The matrix-free checks assess application accuracy; they do not establish tensor-format runtime or memory savings.
- Run manifests record configuration, inputs, source hashes, and environment details. Use a fresh output directory after changing a configuration, and do not run concurrent writers in the same output directory. Hardware, numerical libraries, and model convergence can affect regenerated values.
- This code-focused repository includes the scripts and small reference summaries, not the manuscript, raw datasets, trained models, or original checkpoints. Original checkpoint hashes cannot be independently audited from this repository alone; the runs must be regenerated or the checkpoints supplied separately.
