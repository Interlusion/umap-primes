"""Command line entry point."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .colorings import COLORINGS
from .matrix import cofactor_labels, distinct_rows, factor_matrix, interchangeable_rows
from .sieve import primes_below

DATA = Path("data")
PUBLISHED_URL = "https://johnhw.github.io/umap_primes/data/1e6_pts_2d_int16.npy"


def matrix_path(name: str, n: int) -> Path:
    return DATA / f"matrix_{name}_{n}.npz"


def save_matrix(name: str, x) -> None:
    DATA.mkdir(exist_ok=True)
    sp.save_npz(matrix_path(name, x.shape[0]), x)
    zero = int((np.diff(x.indptr) == 0).sum())
    groups = np.bincount(distinct_rows(x)[1])
    print(
        f"{name}: {x.shape[0]} x {x.shape[1]}, nnz={x.nnz}, mean/row={x.nnz / x.shape[0]:.4f}, "
        f"density={100 * x.nnz / (x.shape[0] * x.shape[1]):.6f} %, zero rows={zero}, "
        f"distinct rows={len(groups)}, largest identical group={groups.max()}"
    )


def cmd_build(args):
    save_matrix("primes", factor_matrix(args.n))


def cmd_control(args):
    from .controls import make_control

    save_matrix(f"{args.name}-{args.draw}", make_control(args.name, args.n, args.draw))


def cmd_embed(args):
    from .embed import FAITHFUL, embed, save_run, svd

    x = sp.load_npz(matrix_path(args.data, args.n))
    name = f"{args.data}_{args.n}_s{args.seed}"
    overrides = {}
    for key, short in (("init", "init"), ("n_neighbors", "nn"), ("min_dist", "md")):
        if getattr(args, key) != FAITHFUL[key]:
            overrides[key] = getattr(args, key)
            name += f"_{short}-{overrides[key]}"

    # `source` lists the matrix rows that are embedded; `target` maps every row to its point.
    n = args.n
    source, target = np.arange(n), np.arange(n)
    if args.shuffle_rows:
        source = np.random.default_rng(args.seed).permutation(n)
        target = np.argsort(source)
        name += "_shuffled"
    elif args.dedup:
        source, target = distinct_rows(x)
        # Keep the first occurrences in integer order.
        order = np.argsort(source)
        source, target = source[order], np.argsort(order)[target]
        name += "_dedup"
    elif args.drop_zero:
        source = np.flatnonzero(np.diff(x.indptr))
        target = np.full(n, -1)
        target[source] = np.arange(len(source))
        name += "_nozero"
    y = x[source]

    if args.exact_neighbors:
        from .metrics import exact_neighbors

        overrides["precomputed_knn"] = exact_neighbors(y, args.n_neighbors, args.seed or 0)
        name += "_exact"
    if args.shuffle_edges:
        name += "_edges"
    if args.svd:
        name += "_svd"
        raw, meta = svd(y, args.seed)
    else:
        raw, meta = embed(y, args.seed, shuffle_edges=args.shuffle_edges, **overrides)
    coords = np.where((target >= 0)[:, None], raw[target], np.nan)
    meta |= {
        "data": args.data,
        "rows_shuffled": args.shuffle_rows,
        "rows_deduplicated": args.dedup,
        "zero_rows_dropped": args.drop_zero,
        "neighbors": "exact, random ties" if args.exact_neighbors else "approximate",
    }
    path = DATA / name
    save_run(path, coords, meta)
    print(
        f"{path}: {meta['runtime_s']} s, {meta['peak_memory_mb']} MB, warnings={meta['warnings']}",
        flush=True,
    )


def cmd_published(args):
    """Save Williamson's own 2D coordinates as a run, so report and plot work on them."""
    from .embed import save_run

    raw = np.load(args.file, allow_pickle=False)
    coords = raw[:, :2].astype(np.float32)  # the third column is 0 in the 2D file
    path = DATA / f"published_{len(coords)}"
    meta = {
        "data": "primes",
        "n": len(coords),
        "source": PUBLISHED_URL,
        "sha256": hashlib.sha256(args.file.read_bytes()).hexdigest(),
        "runtime_s": None,
        "peak_memory_mb": None,
    }
    save_run(path, coords, meta)
    print(path)


def matrix_of(meta: dict, n: int):
    return sp.load_npz(matrix_path(meta.get("data", "primes"), n))


def cmd_report(args):
    """Scores on one representative per distinct nonzero row, so copies cannot inflate them."""
    from .embed import load_run
    from .metrics import (
        exact_neighbors,
        neighbor_preservation,
        order_score,
        same_label_fraction,
        same_label_limit,
    )

    print(
        "run | runtime s | peak MB | true neighbours kept (chance) | same cofactor (chance, max)"
        " | row order of 2D neighbours, 0 = ordered, 1 = random | the same within the 2p thread"
    )
    cached = None
    for run in args.runs:
        coords, meta = load_run(run)
        n = len(coords)
        if cached is None or cached[0] != meta.get("data", "primes"):
            x = matrix_of(meta, n)
            keep = distinct_rows(x)[0]
            keep = np.sort(keep[np.diff(x.indptr)[keep] > 0])
            labels = cofactor_labels(x)[keep]
            sample = None
            if args.sample and args.sample < len(keep):
                rng = np.random.default_rng(0)
                sample = np.sort(rng.choice(len(keep), args.sample, replace=False))
            _, dists = exact_neighbors(x[keep], 16, seed=0, rows=sample)
            cached = (meta.get("data", "primes"), x, keep, labels, dists, sample)
        _, x, keep, labels, dists, sample = cached
        e = coords[keep]
        near = neighbor_preservation(x[keep], dists, e, sample=sample)
        same, chance = same_label_fraction(e, labels)
        cells = [
            run.name,
            meta["runtime_s"],
            meta["peak_memory_mb"],
            f"{near['preserved']:.3f} ({near['chance']:.3f})",
            f"{same:.3f} ({chance:.3f}, max {same_label_limit(labels):.3f})",
            f"{order_score(e, keep):.2f}",
        ]
        if meta.get("data", "primes") == "primes":
            # The numbers 2p with p > n/4: the longest thread, and pairwise tied by distance.
            primes = primes_below(n // 2)
            thread = 2 * primes[primes > n / 4]
            cells.append(f"{order_score(coords[thread], thread):.3f}")
        print(" | ".join(map(str, cells)), flush=True)
        if args.clusters:
            print_clusters(x[keep], keep, e, near["per_row"], n)


def print_clusters(x, integers, coords, preserved, n):
    from sklearn.cluster import HDBSCAN

    from .metrics import cosine_distances

    found = HDBSCAN(min_cluster_size=100, copy=True).fit_predict(coords)
    cofactors, omegas = COLORINGS["cofactor"](n)[integers], np.diff(x.indptr)
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(integers), (2, 20_000))
    print(
        f"clusters: {found.max() + 1}, unclustered: {(found < 0).mean():.3f}, "
        f"mean distance of random pairs: {cosine_distances(x, a, b).mean():.3f}"
    )
    print("size | main cofactor (share) | main omega (share) | mean distance inside | preserved")
    sizes = np.bincount(found[found >= 0])
    for c in np.argsort(-sizes)[:15]:
        members = np.flatnonzero(found == c)
        a, b = rng.choice(members, (2, 5000))
        parts = []
        for values in (cofactors, omegas):
            v, count = np.unique(values[members], return_counts=True)
            parts.append(f"{v[count.argmax()]} ({count.max() / len(members):.2f})")
        inside = cosine_distances(x, a, b).mean()
        print(
            f"{sizes[c]} | {parts[0]} | {parts[1]} | {inside:.3f} | "
            f"{np.nanmean(preserved[members]):.3f}"
        )


def cmd_ties(args):
    """Order by size where the matrix has none: any score below the random range is an artifact."""
    from .embed import load_run
    from .metrics import order_score

    print("run | numbers | count | order, 0 = ordered, 1 = random | range of 20 random orders")
    for run in args.runs:
        coords, meta = load_run(run)
        x = matrix_of(meta, len(coords))
        for c, k in ((1, 1), (2, 2), (2, 3), (3, 3), (5, 5), (6, 6), (10, 10)):
            members = interchangeable_rows(x, c, k)
            if len(members) < 50:  # fake primes can leave a group empty
                print(f"{run.name} | {c}p, n/{k + 1} < p < n/{k} | {len(members)} | too few")
                continue
            rng = np.random.default_rng(0)
            points = coords[members]
            null = [order_score(points, rng.permutation(len(members))) for _ in range(20)]
            print(
                f"{run.name} | {c}p, n/{k + 1} < p < n/{k} | {len(members)} | "
                f"{order_score(points, members):.3f} | {min(null):.3f}-{max(null):.3f}",
                flush=True,
            )


def cmd_stability(args):
    """Pairwise agreement between layouts of the same matrix, on distinct nonzero rows."""
    from itertools import combinations

    from scipy.spatial import procrustes

    from .embed import load_run
    from .metrics import layout_overlap

    loaded = [load_run(run) for run in args.runs]
    x = matrix_of(loaded[0][1], len(loaded[0][0]))
    keep = distinct_rows(x)[0]
    keep = keep[np.diff(x.indptr)[keep] > 0]
    layouts = [coords[keep] for coords, _ in loaded]
    pairs = list(combinations(layouts, 2))
    overlap = [layout_overlap(a, b) for a, b in pairs]
    distance = [procrustes(a, b)[2] for a, b in pairs]
    print(f"{len(layouts)} runs, {len(pairs)} pairs, chance overlap {15 / len(keep):.5f}")
    for label, v in (("neighbour overlap", overlap), ("procrustes", distance)):
        print(f"{label}: mean {np.mean(v):.3f}, min {min(v):.3f}, max {max(v):.3f}")


def cmd_plot(args):
    from .embed import load_run
    from .plot import plot_run, plot_sheet

    loaded = [(run.name, *load_run(run)) for run in args.runs]
    if args.sheet:
        labels = [cofactor_labels(matrix_of(meta, len(c))) for _, c, meta in loaded]
        plot_sheet(loaded, labels, args.sheet, dpi=args.dpi)
        print(args.sheet)
        return
    for stem, coords, meta in loaded:
        for coloring in args.coloring:
            out = args.out / f"{stem}_{coloring}.png"
            plot_run(coords, meta, coloring, out, dpi=args.dpi)
            print(out)


def main():
    parser = argparse.ArgumentParser(prog="umap-primes")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("build", help="build the integer-by-prime matrix")
    p.add_argument("n", type=int)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("control", help="build a null-model matrix")
    p.add_argument("name", choices=["c1", "c1b", "c2", "c3", "c9"])
    p.add_argument("n", type=int)
    p.add_argument("--draw", type=int, default=0, help="seed of the random matrix")
    p.set_defaults(func=cmd_control)

    p = sub.add_parser("embed", help="embed a built matrix with the faithful parameters")
    p.add_argument("n", type=int)
    p.add_argument(
        "--seed",
        type=lambda s: None if s == "none" else int(s),
        default=0,
        help="integer, or 'none' for a parallel run that is not repeatable",
    )
    p.add_argument("--data", default="primes", help="matrix name, e.g. primes or c3-0")
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--min-dist", type=float, default=0.1)
    p.add_argument("--dedup", action="store_true", help="embed distinct rows, map back to all")
    p.add_argument("--drop-zero", action="store_true", help="leave out all-zero rows")
    p.add_argument("--svd", action="store_true", help="linear baseline instead of UMAP")
    p.add_argument("--shuffle-rows", action="store_true", help="test storage-order artifacts")
    p.add_argument("--shuffle-edges", action="store_true", help="randomise layout update order")
    p.add_argument("--init", choices=["spectral", "random"], default="spectral")
    p.add_argument("--exact-neighbors", action="store_true", help="exact search, random ties")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("published", help="import the coordinates of the original 1M image")
    p.add_argument("file", type=Path, help=f"downloaded from {PUBLISHED_URL}")
    p.set_defaults(func=cmd_published)

    p = sub.add_parser("report", help="summarise saved runs")
    p.add_argument("runs", nargs="+", type=Path, help="run paths without extension")
    p.add_argument("--clusters", action="store_true", help="describe the clusters (primes only)")
    p.add_argument(
        "--sample",
        type=int,
        help="score 'true neighbours kept' on this many random rows (needed for 1M)",
    )
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("ties", help="order within groups of numbers the matrix cannot order")
    p.add_argument("runs", nargs="+", type=Path)
    p.set_defaults(func=cmd_ties)

    p = sub.add_parser("stability", help="agreement between runs on the same matrix")
    p.add_argument("runs", nargs="+", type=Path)
    p.set_defaults(func=cmd_stability)

    p = sub.add_parser("plot", help="plot saved runs")
    p.add_argument("runs", nargs="+", type=Path, help="run paths without extension")
    p.add_argument("--coloring", nargs="+", choices=COLORINGS, default=list(COLORINGS))
    p.add_argument("--sheet", type=Path, help="write all runs side by side to this file")
    p.add_argument("--out", type=Path, default=DATA / "figures")
    p.add_argument("--dpi", type=int, default=150)
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    args.func(args)
