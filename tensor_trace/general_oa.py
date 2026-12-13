#!/usr/bin/env python3
"""Strength-two OA over binary extension fields for tensor Hadamard probes."""
import numpy as np
from scipy.linalg import hadamard

IRREDUCIBLE = {2: 0b11, 4: 0b111, 8: 0b1011, 16: 0b10011}


def gf_multiply(a, b, q):
    if q not in IRREDUCIBLE:
        raise ValueError(f"Supported field sizes: {tuple(IRREDUCIBLE)}")
    value = 0
    while b:
        if b & 1:
            value ^= a
        b >>= 1
        a <<= 1
        if a & q:
            a ^= IRREDUCIBLE[q]
    return value


def array(q, modes):
    if q not in IRREDUCIBLE or not (2 <= modes <= q + 1):
        raise ValueError("Need supported q and 2 <= modes <= q+1")
    return np.array([[a, b] + [a ^ gf_multiply(slope, b, q) for slope in range(1, modes - 1)]
                     for a in range(q) for b in range(q)], dtype=int)


def interaction_weight(q, order):
    """Exact variance coefficient for an order-s component, relative to IID."""
    return 1 + (-1) ** order * ((1 - order) * q ** 2 + order * q - 1) / ((q - 1) ** order)


def factors(rng, q, modes):
    indices = array(q, modes)
    h = hadamard(q)
    output = np.empty((q * q, modes, q), dtype=float)
    for j in range(modes):
        signs = rng.choice(np.array([-1.0, 1.0]), size=q)
        permutation = rng.permutation(q)
        frame = signs[:, None] * h[:, permutation]
        output[:, j, :] = frame[:, indices[:, j]].T
    return output
