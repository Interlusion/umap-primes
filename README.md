# umap-primes

A from-scratch reproduction of John Williamson's
[What do numbers look like?](https://johnhw.github.io/umap_primes/index.md.html)
([original code](https://gist.github.com/johnhw/dfc7b8b8519aac530ac97da226c17bd5)),
with controls that test how much of the picture is structure and how much is a UMAP artifact.
The idea and the original images are his; no code or images are copied here.

Status: milestone 2 (N = 100,000). Results are in [docs/FINDINGS.md](docs/FINDINGS.md).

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

Other `embed` options: `--shuffle-rows`, `--exact-neighbors`, `--init random`, and
`--seed none` for a parallel run that is not repeatable.

Coordinates and a JSON record of each run go to `data/` (not committed). Each PNG also
carries its run record (parameters, seed, versions, commit) in its `Description` metadata.
