"""Command line entry point."""

import argparse
from pathlib import Path

import scipy.sparse as sp

from .colorings import COLORINGS
from .matrix import factor_matrix

DATA = Path("data")


def matrix_path(n: int) -> Path:
    return DATA / f"primes_{n}.npz"


def cmd_build(args):
    x = factor_matrix(args.n)
    DATA.mkdir(exist_ok=True)
    sp.save_npz(matrix_path(args.n), x)
    print(
        f"{x.shape[0]} x {x.shape[1]}, nnz={x.nnz}, mean/row={x.nnz / x.shape[0]:.4f}, "
        f"density={100 * x.nnz / (x.shape[0] * x.shape[1]):.6f} %"
    )


def cmd_embed(args):
    from .embed import embed, save_run

    coords, meta = embed(sp.load_npz(matrix_path(args.n)), args.seed)
    path = DATA / f"primes_{args.n}_s{args.seed}"
    save_run(path, coords, meta)
    print(
        f"{path}: {meta['runtime_s']} s, {meta['peak_memory_mb']} MB, "
        f"knn={meta['knn']}, warnings={meta['warnings']}"
    )


def cmd_plot(args):
    from .embed import load_run
    from .plot import plot_run

    coords, meta = load_run(args.run)
    for coloring in args.coloring:
        out = args.out / f"{args.run.stem}_{coloring}.png"
        plot_run(coords, meta, coloring, out, dpi=args.dpi)
        print(out)


def main():
    parser = argparse.ArgumentParser(prog="umap-primes")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("build", help="build the integer-by-prime matrix")
    p.add_argument("n", type=int)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("embed", help="embed a built matrix with the faithful parameters")
    p.add_argument("n", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("plot", help="plot a saved run")
    p.add_argument("run", type=Path, help="run path without extension, e.g. data/primes_10000_s0")
    p.add_argument("--coloring", nargs="+", choices=COLORINGS, default=list(COLORINGS))
    p.add_argument("--out", type=Path, default=DATA / "figures")
    p.add_argument("--dpi", type=int, default=150)
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    args.func(args)
