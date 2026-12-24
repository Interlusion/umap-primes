"""Exact neighbours and measures of how a 2D layout relates to known labels."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def exact_neighbors(x: sp.csr_matrix, k: int, seed: int, rows=None, threads=4):
    """Exact k nearest rows by cosine distance, the row itself first.

    rows: search only for these rows (among all rows of x); default is every row.
    Ties are broken at random, so row order carries no information. Distance conventions
    match umap: two zero rows are at 0, a zero row and any other row at 1.
    """
    n = x.shape[0]
    queries = np.arange(n) if rows is None else np.asarray(rows)
    # Each thread holds a few dense chunk-by-n arrays, so the chunk shrinks as n grows.
    chunk = max(1, min(500, 50_000_000 // n))
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    unit = (sp.diags(1 / np.where(norms > 0, norms, 1)) @ x).tocsr().astype(np.float32)
    transposed = unit.T.tocsr()
    zero = np.flatnonzero(norms == 0)
    indices = np.empty((len(queries), k), dtype=np.int32)
    dists = np.empty((len(queries), k), dtype=np.float32)

    def work(start):
        out = slice(start, start + chunk)
        rows = queries[out]
        d = 1 - (unit[rows] @ transposed).toarray()
        np.maximum(d, 0, out=d)
        d[np.ix_(norms[rows] == 0, zero)] = 0
        # Far below the smallest gap between distinct distances, far above float32 noise.
        rng = np.random.default_rng([seed, start])
        keys = d + rng.random(d.shape, dtype=np.float32) * 1e-4
        keys[np.arange(len(rows)), rows] = -1
        near = np.argpartition(keys, k, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(keys, near, 1), axis=1)
        indices[out] = np.take_along_axis(near, order, 1)
        # Sorted: rounding noise within a tie must not make distances decrease.
        dists[out] = np.sort(np.take_along_axis(d, indices[out], 1), axis=1)
        dists[out, 0] = 0

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, range(0, len(queries), chunk)))
    return indices, dists


def layout_neighbors(coords: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest other points in the layout."""
    found = NearestNeighbors(n_neighbors=k).fit(coords)
    return found.kneighbors(return_distance=False)


def same_label_fraction(coords, labels, k=15) -> tuple[float, float]:
    """Share of 2D neighbours with the same label, and the share expected by chance."""
    observed = (labels[layout_neighbors(coords, k)] == labels[:, None]).mean()
    _, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    return float(observed), float((counts * (counts - 1)).sum() / (n * (n - 1)))


def same_label_limit(labels, k=15) -> float:
    """Highest possible same_label_fraction: small groups cannot fill k neighbours."""
    _, group, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return float(np.minimum(1, (counts[group] - 1) / k).mean())


def order_score(coords, position, k=5) -> float:
    """Mean gap in rank of `position` between 2D neighbours: 0 = ordered, 1 = random."""
    rank = np.argsort(np.argsort(position))
    gaps = np.abs(rank[layout_neighbors(coords, k)] - rank[:, None])
    return float(gaps.mean() / (len(rank) / 3))


def cosine_distances(x: sp.csr_matrix, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between rows a[i] and b[i] of a matrix without zero rows."""
    unit = sp.diags(1 / np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())) @ x
    unit = unit.tocsr()
    return 1 - np.asarray(unit[a].multiply(unit[b]).sum(axis=1)).ravel()


def neighbor_preservation(x, dists, coords, k=15, seed=0, sample=None) -> dict:
    """Share of 2D neighbours that are true k-nearest neighbours, counting ties as correct.

    dists: exact distances from exact_neighbors(x, k + 1). A neighbour counts if it is no
    farther than the k-th nearest row. Rows without k related rows are left out: their k-th
    distance is 1, so anything would count. `chance` uses random rows as neighbours.
    sample: the rows that dists was computed for, if not all; only these are scored.
    """
    limit = np.ones(len(coords))
    limit[slice(None) if sample is None else sample] = dists[:, k]
    rows = np.flatnonzero(limit < 1 - 1e-5)
    n = len(coords)

    def hits(neighbors):
        d = cosine_distances(x, np.repeat(rows, k), neighbors.ravel())
        return (d <= np.repeat(limit[rows], k) + 1e-5).reshape(-1, k).mean(axis=1)

    per_row = np.full(n, np.nan)
    per_row[rows] = hits(layout_neighbors(coords, k)[rows])
    random = np.random.default_rng(seed).integers(0, n, (len(rows), k))
    return {
        "preserved": float(np.nanmean(per_row)),
        "chance": float(hits(random).mean()),
        "rows_used": len(rows) / len(dists),
        "per_row": per_row,
    }


def layout_overlap(a, b, k=15) -> float:
    """Mean share of k nearest 2D neighbours that two layouts have in common."""
    na, nb = layout_neighbors(a, k), layout_neighbors(b, k)
    return float(np.mean([len(np.intersect1d(p, q)) for p, q in zip(na, nb, strict=True)]) / k)
