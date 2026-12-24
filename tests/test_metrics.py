import numpy as np
from sklearn.metrics import pairwise_distances

from umap_primes.colorings import liouville, mobius
from umap_primes.matrix import factor_matrix
from umap_primes.metrics import (
    exact_neighbors,
    layout_overlap,
    neighbor_preservation,
    order_score,
    same_label_fraction,
    same_label_limit,
)


def test_exact_neighbors_match_brute_force():
    x = factor_matrix(1200)
    true = pairwise_distances(x.toarray(), metric="cosine")
    true[:2, :2] = 0
    indices, dists = exact_neighbors(x, 15, seed=0)
    np.fill_diagonal(true, -1)
    expected = np.maximum(np.sort(true, axis=1)[:, :15], 0)
    np.testing.assert_allclose(dists, expected, atol=1e-5)
    np.testing.assert_allclose(
        np.maximum(np.take_along_axis(true, indices, 1), 0), dists, atol=1e-5
    )
    assert (indices[:, 0] == np.arange(1200)).all()
    assert all(len(set(row)) == 15 for row in indices)


def test_layout_measures():
    rng = np.random.default_rng(0)
    line = np.column_stack([np.arange(2000.0), np.zeros(2000)])
    assert order_score(line, np.arange(2000)) < 0.01
    assert abs(order_score(line, rng.permutation(2000)) - 1) < 0.05
    observed, chance = same_label_fraction(line, np.arange(2000) // 1000)
    assert observed > 0.98 and abs(chance - 0.5) < 0.01


def test_mobius_and_liouville():
    assert mobius(13)[1:].tolist() == [1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0]
    assert liouville(13)[1:].tolist() == [1, -1, -1, 1, -1, 1, -1, -1, 1, 1, -1, -1]


def test_neighbor_preservation_matches_brute_force():
    x = factor_matrix(400)[2:]
    coords = np.random.default_rng(0).random((398, 2))
    true = pairwise_distances(x.toarray(), metric="cosine")
    np.fill_diagonal(true, -1)
    _, dists = exact_neighbors(x, 16, seed=0)
    result = neighbor_preservation(x, dists, coords)
    planar = pairwise_distances(coords)
    np.fill_diagonal(planar, np.inf)
    expected = []
    for i in range(398):
        limit = np.sort(true[i])[15]
        if limit < 1 - 1e-5:
            expected.append((true[i][np.argsort(planar[i])[:15]] <= limit + 1e-5).mean())
    assert abs(result["preserved"] - np.mean(expected)) < 1e-9
    assert abs(result["rows_used"] - len(expected) / 398) < 1e-9


def test_sampled_rows_get_the_same_distances_and_scores():
    x = factor_matrix(3000)[2:]
    coords = np.random.default_rng(0).random((2998, 2))
    sample = np.sort(np.random.default_rng(1).choice(2998, 700, replace=False))
    _, dists = exact_neighbors(x, 16, seed=0)
    indices, sampled = exact_neighbors(x, 16, seed=0, rows=sample)
    np.testing.assert_allclose(sampled, dists[sample], atol=1e-6)
    assert (indices[:, 0] == sample).all()
    full = neighbor_preservation(x, dists, coords)["per_row"]
    part = neighbor_preservation(x, sampled, coords, sample=sample)["per_row"]
    np.testing.assert_array_equal(part[sample], full[sample])
    assert np.isnan(np.delete(part, sample)).all()


def test_layout_overlap():
    rng = np.random.default_rng(0)
    a, b = rng.random((2, 1000, 2))
    assert layout_overlap(a, a * 3 + 1) == 1
    assert layout_overlap(a, b) < 0.05


def test_same_label_limit():
    assert same_label_limit(np.zeros(100)) == 1
    assert same_label_limit(np.arange(100)) == 0
    mixed = same_label_limit(np.repeat([0, 1], [16, 4]))
    assert abs(mixed - (16 * 1 + 4 * 3 / 15) / 20) < 1e-12
