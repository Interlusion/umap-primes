import numpy as np

from umap_primes.embed import embed, load_run, save_run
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


def test_run_names_with_dots_do_not_collide(tmp_path):
    for value in (0.02, 0.5):
        save_run(tmp_path / f"run_md-{value}", np.full((2, 2), value), {"v": value})
    coords, meta = load_run(tmp_path / "run_md-0.02")
    assert meta["v"] == 0.02 and (coords == 0.02).all()
