"""Command line entry point."""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .colorings import COLORINGS
from .matrix import factor_matrix
from .sieve import primes_below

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
    from .embed import FAITHFUL, embed, save_run

    x = sp.load_npz(matrix_path(args.n))
    name = f"primes_{args.n}_s{args.seed}"
    overrides = {}
    if args.init != FAITHFUL["init"]:
        overrides["init"] = args.init
        name += f"_init-{args.init}"
    # With --shuffle-rows: same rows, other storage order, coordinates saved in integer order.
    order = np.arange(args.n)
    if args.shuffle_rows:
        order = np.random.default_rng(args.seed).permutation(args.n)
        name += "_shuffled"
    x = x[order]
    if args.exact_neighbors:
        from .metrics import exact_neighbors

        overrides["precomputed_knn"] = exact_neighbors(x, FAITHFUL["n_neighbors"], args.seed or 0)
        name += "_exact"
    if args.shuffle_edges:
        name += "_edges"
    raw, meta = embed(x, args.seed, shuffle_edges=args.shuffle_edges, **overrides)
    coords = np.empty_like(raw)
    coords[order] = raw
    meta["rows_shuffled"] = args.shuffle_rows
    meta["neighbors"] = "exact, random ties" if args.exact_neighbors else "approximate"
    path = DATA / name
    save_run(path, coords, meta)
    print(
        f"{path}: {meta['runtime_s']} s, {meta['peak_memory_mb']} MB, "
        f"knn={meta['knn']}, warnings={meta['warnings']}"
    )


def cmd_report(args):
    from .embed import load_run
    from .metrics import order_score, same_label_fraction

    print(
        "run | runtime s | peak MB | same cofactor (chance) | order of 2p thread by integer"
        " | by storage"
    )
    for run in args.runs:
        coords, meta = load_run(run)
        n = len(coords)
        same, chance = same_label_fraction(coords, COLORINGS["cofactor"](n))
        # The numbers 2p with p > n/4: the longest thread, and pairwise tied by distance.
        primes = primes_below(n // 2)
        thread = 2 * primes[primes > n / 4]
        position = np.arange(n)
        if meta["rows_shuffled"]:
            order = np.random.default_rng(meta["seed"]).permutation(n)
            position[order] = np.arange(n)
        print(
            f"{run.stem} | {meta['runtime_s']} | {meta['peak_memory_mb']} | "
            f"{same:.3f} ({chance:.3f}) | {order_score(coords[thread], thread):.3f} | "
            f"{order_score(coords[thread], position[thread]):.3f}"
        )


def cmd_plot(args):
    from .embed import load_run
    from .plot import plot_run

    for run in args.runs:
        coords, meta = load_run(run)
        for coloring in args.coloring:
            out = args.out / f"{run.stem}_{coloring}.png"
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
    p.add_argument(
        "--seed",
        type=lambda s: None if s == "none" else int(s),
        default=0,
        help="integer, or 'none' for a parallel run that is not repeatable",
    )
    p.add_argument("--shuffle-rows", action="store_true", help="test storage-order artifacts")
    p.add_argument("--shuffle-edges", action="store_true", help="randomise layout update order")
    p.add_argument("--init", choices=["spectral", "random"], default="spectral")
    p.add_argument("--exact-neighbors", action="store_true", help="exact search, random ties")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("report", help="summarise saved runs")
    p.add_argument("runs", nargs="+", type=Path, help="run paths without extension")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("plot", help="plot saved runs")
    p.add_argument("runs", nargs="+", type=Path, help="run paths without extension")
    p.add_argument("--coloring", nargs="+", choices=COLORINGS, default=list(COLORINGS))
    p.add_argument("--out", type=Path, default=DATA / "figures")
    p.add_argument("--dpi", type=int, default=150)
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    args.func(args)
