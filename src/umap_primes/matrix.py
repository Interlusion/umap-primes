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
