import numpy as np
import pytest

from umap_primes.controls import PAGE_DENSITY, make_control
from umap_primes.matrix import factor_matrix

N = 3000


def sums(x):
    return np.diff(x.indptr), np.bincount(x.indices, minlength=x.shape[1])


@pytest.mark.parametrize("name", ["c1", "c1b", "c2", "c3", "c9"])
def test_controls_are_binary_and_repeatable(name):
    x = make_control(name, N, draw=0)
    assert x.shape[0] == N and x.dtype == np.float32
    assert (x.data == 1).all()  # duplicates would have been summed to 2
    assert (x != make_control(name, N, draw=0)).nnz == 0
    other = make_control(name, N, draw=1)
    assert other.shape != x.shape or (x != other).nnz > 0


def test_margins():
    real = factor_matrix(N)
    rows, cols = sums(real)

    c1 = make_control("c1", N, 0)
    assert c1.shape == real.shape and c1.nnz == real.nnz

    c1b = make_control("c1b", N, 0)
    assert abs(c1b.nnz / np.prod(c1b.shape) - PAGE_DENSITY) < 1e-6

    c2 = make_control("c2", N, 0)
    assert (sums(c2)[1] == cols).all() and not (sums(c2)[0] == rows).all()

    c3 = make_control("c3", N, 0)
    assert (sums(c3)[0] == rows).all() and (sums(c3)[1] == cols).all()
    kept = c3.multiply(real).nnz / real.nnz
    assert kept < 0.5  # actually mixed; column 2 alone keeps many entries by chance


def test_fake_primes_with_the_real_primes_give_the_real_matrix(monkeypatch):
    from umap_primes import controls
    from umap_primes.sieve import primes_below

    class RealPrimes:
        def random(self, size):
            out = np.ones(size)
            out[primes_below(size + 2) - 2] = 0
            return out

    fake = controls.fake_primes(N, RealPrimes())
    assert (fake != factor_matrix(N)).nnz == 0


def test_order_report_skips_groups_that_a_fake_draw_leaves_empty(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from umap_primes import cli
    from umap_primes.embed import save_run

    monkeypatch.setattr(cli, "DATA", tmp_path)
    cli.save_matrix("c9-4", make_control("c9", 2000, 4))
    coords = np.random.default_rng(0).random((2000, 2))
    save_run(tmp_path / "run", coords, {"data": "c9-4"})
    cli.cmd_ties(Namespace(runs=[tmp_path / "run"]))
    out = capsys.readouterr().out
    assert out.count("run | ") == 8 and "too few" in out
