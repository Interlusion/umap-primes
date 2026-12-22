import numpy as np
import pytest

from umap_primes.colorings import cofactor
from umap_primes.matrix import factor_matrix
from umap_primes.sieve import largest_prime_factor, omega, primes_below, radical


def distinct_primes(m):
    return [p for p in range(2, m + 1) if m % p == 0 and all(p % q for q in range(2, p))]


def row_group_sizes(x):
    """Sizes of groups of identical rows, from the matrix itself (random 64-bit row hash)."""
    weights = np.random.default_rng(0).integers(1, 2**62, x.shape[1], dtype=np.int64)
    hashes = np.add.reduceat(np.append(weights[x.indices], 0), x.indptr[:-1])
    hashes[np.diff(x.indptr) == 0] = 0
    return np.unique(hashes, return_inverse=True, return_counts=True)


@pytest.mark.parametrize("n", [2, 3, 4, 11, 12, 300])
def test_matches_brute_force(n):
    x = factor_matrix(n)
    primes = primes_below(n)
    assert list(primes) == [p for p in range(2, n) if distinct_primes(p) == [p]]
    assert x.shape == (n, len(primes))
    for m in range(n):
        expected = distinct_primes(m) if m >= 2 else []
        assert list(primes[x[m].indices]) == expected
        assert omega(n)[m] == len(expected)
        assert radical(n)[m] == np.prod(expected, dtype=int)
        assert largest_prime_factor(n)[m] == max(expected, default=1)


def test_multiplicity_is_ignored():
    x = factor_matrix(100).toarray()
    assert (x[2] == x[4]).all() and (x[2] == x[8]).all()


def test_cofactor():
    c = cofactor(100)
    assert (c[7], c[8], c[14], c[12], c[90]) == (1, 1, 2, 2, 6)


def test_expected_values_for_one_million():
    n = 1_000_000
    x = factor_matrix(n)
    row_sums = np.diff(x.indptr)
    assert x.dtype == np.float32
    assert x.shape == (n, 78_498)
    assert x.nnz == 2_853_706
    assert row_sums.max() == 7
    assert (row_sums == omega(n)).all()
    assert (x.data == 1).all()
    assert round(100 * x.nnz / (n * 78_498), 6) == 0.003635
    assert (np.bincount(x.indices) == 1).sum() == 36_960

    _, group, counts = row_group_sizes(x)
    assert len(counts) == 607_926
    assert counts.max() == 260
    assert group[210] == counts.argmax()
