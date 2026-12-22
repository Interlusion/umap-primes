"""Null models: matrices that share some properties of the real one but not the arithmetic."""

import numba
import numpy as np
import scipy.sparse as sp

from .matrix import factor_matrix

PAGE_DENSITY = 0.0024  # the 0.24 % stated on Williamson's page


def _binary(rows, cols, shape) -> sp.csr_matrix:
    x = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)
    x.sort_indices()
    return x


def uniform(shape, nnz: int, rng) -> sp.csr_matrix:
    """Exactly nnz ones, placed uniformly at random."""
    cells = rng.choice(shape[0] * shape[1], size=nnz, replace=False, shuffle=False)
    return _binary(*np.divmod(cells, shape[1]), shape)


def shuffle_columns(x: sp.csr_matrix, rng) -> sp.csr_matrix:
    """Permute every column independently: keeps column sums only."""
    n = x.shape[0]
    counts = np.bincount(x.indices, minlength=x.shape[1])
    rows = np.concatenate([rng.choice(n, c, replace=False, shuffle=False) for c in counts])
    return _binary(rows, np.repeat(np.arange(x.shape[1]), counts), x.shape)


@numba.njit
def _swap(indptr, row_of, cols, attempts, seed):
    np.random.seed(seed)
    done = 0
    for _ in range(attempts):
        a, b = np.random.randint(0, len(cols)), np.random.randint(0, len(cols))
        ra, rb, ca, cb = row_of[a], row_of[b], cols[a], cols[b]
        if ra == rb or ca == cb:
            continue
        if (cols[indptr[ra] : indptr[ra + 1]] == cb).any():
            continue
        if (cols[indptr[rb] : indptr[rb + 1]] == ca).any():
            continue
        cols[a], cols[b] = cb, ca
        done += 1
    return done


def swap_edges(x: sp.csr_matrix, rng, attempts_per_entry=100) -> sp.csr_matrix:
    """Random degree-preserving swaps: keeps row sums and column sums."""
    rows = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
    cols = x.indices.copy()
    _swap(x.indptr, rows, cols, attempts_per_entry * x.nnz, int(rng.integers(2**31)))
    return _binary(rows, cols, x.shape)


def fake_primes(n: int, rng) -> sp.csr_matrix:
    """The first n "integers" built from random primes.

    Every m >= 2 is a fake prime with probability 1/ln(m) (Cramer's model). Rows are all
    products of fake primes, with multiplicity, ordered by size, after the two zero rows.
    """
    limit = 8 * n
    m = np.arange(2, limit)
    primes = m[rng.random(len(m)) < 1 / np.log(m)].tolist()

    products = []  # (value, distinct columns)

    def extend(value, first, columns):
        for i in range(first, len(primes)):
            power = value * primes[i]
            if power >= limit:
                break
            extended = (*columns, i)
            while power < limit:
                products.append((power, extended))
                extend(power, i + 1, extended)
                power *= primes[i]

    extend(1, 0, ())
    products.sort()
    assert len(products) >= n - 2, "too few fake integers, raise the limit"
    chosen = [columns for _, columns in products[: n - 2]]
    rows = np.repeat(np.arange(2, n), [len(c) for c in chosen])
    cols = np.concatenate(chosen)
    return _binary(rows, cols, (n, int(cols.max()) + 1))


def make_control(name: str, n: int, draw: int) -> sp.csr_matrix:
    rng = np.random.default_rng([sorted(CONTROLS).index(name), draw])
    return CONTROLS[name](n, rng)


def _c1(n, rng):
    x = factor_matrix(n)
    return uniform(x.shape, x.nnz, rng)


def _c1b(n, rng):
    shape = factor_matrix(n).shape
    return uniform(shape, round(PAGE_DENSITY * shape[0] * shape[1]), rng)


CONTROLS = {
    "c1": _c1,
    "c1b": _c1b,
    "c2": lambda n, rng: shuffle_columns(factor_matrix(n), rng),
    "c3": lambda n, rng: swap_edges(factor_matrix(n), rng),
    "c9": fake_primes,
}
