# umap-primes

A from-scratch reproduction of John Williamson's
[What do numbers look like?](https://johnhw.github.io/umap_primes/index.md.html)
([original code](https://gist.github.com/johnhw/dfc7b8b8519aac530ac97da226c17bd5)),
with controls that test how much of the picture is structure and how much is a UMAP artifact.
The idea and the original images are his; no code or images are copied here.

Status: milestone 1 (N = 10,000). Notes are in [docs/FINDINGS.md](docs/FINDINGS.md).

## Usage

```
uv sync
uv run umap-primes build 10000
uv run umap-primes embed 10000 --seed 0
uv run umap-primes embed 10000 --seed 0 --shuffle-rows
uv run umap-primes plot data/primes_10000_s0
uv run pytest
```

Coordinates and a JSON record of each run go to `data/` (not committed). Each PNG also
carries its run record (parameters, seed, versions, commit) in its `Description` metadata.

| Integer order | Rows shuffled before embedding |
|---|---|
| ![](figures/primes_10000_s0_index.png) | ![](figures/primes_10000_s0_shuffled_index.png) |
| ![](figures/primes_10000_s0_cofactor.png) | ![](figures/primes_10000_s0_shuffled_cofactor.png) |

Top: coloured by integer. Bottom: coloured by the product of all distinct prime factors
except the largest.
