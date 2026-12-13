# Prespecified five-mode effective-dimension extension

This protocol fixes the following extension before its results are inspected.
The question is whether the interaction mechanism survives a larger, five-mode
representation and a different feature construction. These are still small
materialized operators and cannot establish large-scale speed or tensor-network
performance.

## Models

Use the same four-class UCI Bean, Letter A-D, Vehicle, Steel first four faults,
and Landsat classes 1-4 as the existing study. Keep the original seeds and
Landsat train/test split. Add sklearn's handwritten digits restricted to 0-3 as
a sixth dataset, with stratified 70/30 splits and seeds 201, 202 and 203. This
dataset was not part of the external evaluation, but it was used in an earlier
development stage, so it is not a fully independent holdout from the entire
research process.

For each training fold, standardize the raw data, transform it with 256 random
Fourier features for an RBF kernel using gamma=1/(raw feature count) and seed
7315, then standardize each transformed feature on the training fold. Fit a
four-class L-BFGS multinomial logistic classifier (C=1, tolerance 1e-7, max
4000 iterations) and require convergence. Use held-out accuracy only to
describe fitted models. Form the data-average weight-block softmax Hessian plus
1e-3 I, and A=H(H+0.1 I)^(-1). Its dimension is 4 x 256 = 1024. Interpret
coordinates as 4 x 4 x 4 x 4 x 4, with the class index first. Use all 16
models, including negative or inconclusive results.

## Evaluation

For each fixed operator, calculate exact tensor-sign ANOVA components via an
independent Walsh-coefficient accumulation, and verify the implementation
against the previously used sign-moment contraction and exhaustive enumeration
of a smaller case. Evaluate exact array, tensor-iid, global-frame, one-mode
frame, and unrestricted dense Rademacher variances at budgets 32, 64 and 128.
The five-mode array is the linear OA(16,5,4,2) from `general_oa.array`.

For each operator and budget 64 and 128, run 128 independent repetitions for
direct array and unrestricted Gaussian Hutch++, using independent method seeds.
Hutch++ uses 63 or 126 unrestricted products. Report all source/split ratios,
fixed-operator Monte Carlo uncertainty, and budget effects; no timing claim is
planned. Exact variance is the primary tensor comparison. Repetitions are probe
randomness conditional on a trained model, not independent datasets. Any
deviation or failure will be recorded explicitly.

Check a prespecified sample of effective-dimension products using
data-level Hessian-vector products and conjugate gradients, without counting
validation costs as a timing benchmark. The exact trace and variances rely on
the materialized matrix.
