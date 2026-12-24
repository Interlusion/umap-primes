import numpy as np
import pytest

from umap_primes.colorings import cofactor
from umap_primes.controls import make_control
from umap_primes.matrix import (
    cofactor_labels,
    distinct_rows,
    factor_matrix,
    interchangeable_rows,
)
from umap_primes.sieve import largest_prime_factor, omega, primes_below, radical


def distinct_primes(m):
    return [p for p in range(2, m + 1) if m % p == 0 and all(p % q for q in range(2, p))]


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


def test_cofactor_labels_match_the_integer_definition():
    labels, c = cofactor_labels(factor_matrix(3000)), cofactor(3000)
    pairs = set(zip(labels.tolist(), c.tolist(), strict=True))
    assert len(pairs) == len(set(labels.tolist())) == len(set(c.tolist()))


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

    first, group = distinct_rows(x)
    counts = np.bincount(group)
    assert (radical(n)[first][group] == radical(n)).all()
    assert len(counts) == 607_926
    assert counts.max() == 260
    assert group[210] == counts.argmax()


@pytest.mark.parametrize("k", [1, 2, 3, 6])
@pytest.mark.parametrize("name", ["primes", "c9"])
def test_swapping_interchangeable_primes_leaves_the_matrix_unchanged(name, k):
    n = 5000
    x = factor_matrix(n) if name == "primes" else make_control("c9", n, 0)
    multiples = np.array([interchangeable_rows(x, c, k) for c in range(1, k + 1)])
    assert multiples.shape[1] > 1
    p, q = multiples[:, 0], multiples[:, -1]
    if name == "primes":
        assert p.tolist() == [c * p[0] for c in range(1, k + 1)]
    rows, cols = np.arange(n), np.arange(x.shape[1])
    rows[p], rows[q] = q, p
    i, j = x[p[0]].indices[0], x[q[0]].indices[0]
    cols[[i, j]] = j, i
    assert (x[rows][:, cols] != x).nnz == 0
