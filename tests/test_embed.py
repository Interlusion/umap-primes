import numpy as np

from umap_primes.embed import embed
from umap_primes.matrix import factor_matrix


def test_same_seed_same_coordinates():
    x = factor_matrix(5000)  # above 4096, so the approximate neighbour search is covered
    a, meta = embed(x, seed=1, n_epochs=20)
    b, _ = embed(x, seed=1, n_epochs=20)
    np.testing.assert_array_equal(a, b)
    assert meta["umap_params"]["init"] == "spectral"
    assert meta["seed"] == 1


def test_shuffled_edges_only_changes_the_layout_order():
    import umap.umap_

    original = umap.umap_.optimize_layout_euclidean
    x = factor_matrix(2000)
    plain, _ = embed(x, seed=1, n_epochs=20)
    shuffled, meta = embed(x, seed=1, n_epochs=20, shuffle_edges=True)
    again, _ = embed(x, seed=1, n_epochs=20)
    assert meta["edges_shuffled"] and not np.array_equal(plain, shuffled)
    np.testing.assert_array_equal(plain, again)
    assert umap.umap_.optimize_layout_euclidean is original
