# umap-primes

A from-scratch reproduction of John Williamson's
[What do numbers look like?](https://johnhw.github.io/umap_primes/index.md.html)
([original code](https://gist.github.com/johnhw/dfc7b8b8519aac530ac97da226c17bd5)),
with controls that test how much of the picture is structure and how much is a UMAP artifact.
The idea and the original images are his; no code or images are copied here.

Status: milestone 4 of 5 (all controls at N = 100,000, main runs at 1,000,000). Results are in
[docs/FINDINGS.md](docs/FINDINGS.md). In short: the threads are an optimizer artifact, the
clusters are groups of numbers with the same small prime factors, and random "fake primes"
give the same kind of picture as the real ones. The published 1M layout also orders numbers in a
way that the data cannot explain.

| Default | Layout updates in random order |
|---|---|
| ![](figures/primes_100000_s0_index.png) | ![](figures/primes_100000_s0_edges_index.png) |

First 100,000 integers coloured by size. The threads on the left are produced by the order in
which UMAP's optimizer visits the points, not by the numbers.

## Usage

```
uv sync
uv run umap-primes build 100000
uv run umap-primes embed 100000 --seed 0                    # about 6 min, one core
uv run umap-primes embed 100000 --seed 0 --shuffle-edges    # right-hand figure
uv run umap-primes plot data/primes_100000_s0 data/primes_100000_s0_edges
uv run umap-primes report data/primes_100000_s0 data/primes_100000_s0_edges
uv run pytest
```

Null models are built with `control` and embedded with `--data`:

```
uv run umap-primes control c9 100000                        # c1, c1b, c2, c3 or c9
uv run umap-primes embed 100000 --data c9-0
uv run umap-primes report data/c9-0_100000_s0
uv run umap-primes stability data/primes_100000_s0 data/primes_100000_s1
uv run umap-primes plot data/primes_100000_s0 data/c9-0_100000_s0 --sheet sheet.png
```

At 1,000,000 an `embed` run takes about an hour and 10 GB, and `report` needs `--sample`:

```
uv run umap-primes report --sample 20000 data/primes_1000000_s0
uv run umap-primes ties data/primes_1000000_s0              # order that the data cannot contain
uv run umap-primes published 1e6_pts_2d_int16.npy           # import the original coordinates
```

The [original coordinates](https://johnhw.github.io/umap_primes/data/1e6_pts_2d_int16.npy) are
not included here.

Other `embed` options: `--n-neighbors`, `--min-dist`, `--dedup`, `--drop-zero`, `--svd`, `--shuffle-rows`, `--exact-neighbors`, `--init random`, and
`--seed none` for a parallel run that is not repeatable.

Coordinates and a JSON record of each run go to `data/` (not committed). Each PNG also
carries its run record (parameters, seed, versions, commit) in its `Description` metadata.
Commit hashes in runs from before 2026-12-23 are listed in [docs/COMMIT-MAP.md](docs/COMMIT-MAP.md).
