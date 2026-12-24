"""Binary integer-by-prime divisibility matrix."""

import numpy as np
import scipy.sparse as sp

from .sieve import primes_below


def factor_matrix(n: int) -> sp.csr_matrix:
    """Rows are 0..n-1, columns the primes below n; entry 1 if the prime divides the integer.

    Rows 0 and 1 are all zero, as in the original (its loop starts at 2).
    """
    primes = primes_below(n)
    counts = (n - 1) // primes  # multiples p, 2p, ... < n
    indptr = np.concatenate([[0], np.cumsum(counts)])
    rows = np.empty(indptr[-1], dtype=np.int32)
    for p, start, stop in zip(primes, indptr[:-1], indptr[1:], strict=True):
        rows[start:stop] = np.arange(p, n, p)
    data = np.ones(len(rows), dtype=np.float32)
    x = sp.csc_matrix((data, rows, indptr), shape=(n, len(primes))).tocsr()
    x.sort_indices()
    return x


def _hash_rows(x: sp.csr_matrix, last_dropped: bool) -> np.ndarray:
    """64-bit hash of each row's column set (0 if empty), optionally without the last column."""
    weights = np.random.default_rng(0).integers(1, 2**62, x.shape[1], dtype=np.int64)
    totals = np.concatenate([[0], np.cumsum(weights[x.indices])])  # wraps; differences are exact
    ends = np.maximum(x.indptr[1:] - last_dropped, x.indptr[:-1])
    return totals[ends] - totals[x.indptr[:-1]]


def distinct_rows(x: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """(first index of each distinct row, position in that list for every row)."""
    _, first, inverse = np.unique(_hash_rows(x, False), return_index=True, return_inverse=True)
    return first, inverse


def cofactor_labels(x: sp.csr_matrix) -> np.ndarray:
    """Equal for rows that agree in every column except their last (largest prime)."""
    return _hash_rows(x, True)


def interchangeable_rows(x: sp.csr_matrix, c: int, k: int) -> np.ndarray:
    """Rows c * p for all primes p with exactly k multiples in range (c <= k).

    Swapping two such primes together with their k rows leaves x unchanged, so x holds no
    order for these rows. Works for real and fake primes. The 50 smallest primes are left
    out: the argument needs p to be larger than its k-th multiplier.
    """
    columns = x.tocsc()
    columns.sort_indices()
    primes = np.flatnonzero(np.diff(columns.indptr) == k)
    return columns.indices[columns.indptr[primes[primes >= 50]] + c - 1]
