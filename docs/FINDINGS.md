# Findings (preliminary: N = 100,000, controls C1-C8 not run yet)

## Setup

umap-learn 0.6.1 with `compatibility_layout=True`, i.e. its 0.5.x pipeline, the closest
available match to 2018. Since 0.6 the package also has a new pipeline (Adam, hard negative
sampling, recursive initialisation); `init='auto'` means spectral only in the compatibility
pipeline. All parameters are pinned in `embed.py`.

## What reproduced

Threads with a smooth colour gradient, detached islands, star-shaped clusters and a diffuse
centre containing the primes: the same kinds of shapes as in the published 1M image. This is a
judgement by eye, at a tenth of the size.

## The threads are an optimizer artifact

The longest thread is the numbers 2p. Cosine distance makes all pairs of them exactly equally
far apart (p > N/4 below), so the data holds no order for them. Order score: mean rank gap
between 2D neighbours within the thread, 0 = ordered by integer, 1 = random.

| N = 100,000 | seed | order by integer | order by storage position | same cofactor |
|---|---|---|---|---|
| Faithful | 0 | 0.005 | same | 0.693 |
| Faithful | 1 | 0.015 | same | 0.699 |
| Random initialisation | 0 | 0.042 | same | 0.687 |
| Exact neighbours, random ties | 0 | 0.011 | same | 0.512 |
| Rows shuffled | 0 | 0.995 | 0.034 | 0.690 |
| Rows shuffled, exact neighbours | 0 | 0.983 | 0.013 | 0.560 |
| **Update order shuffled** | 0 | **1.005** | same | 0.692 |
| **Update order shuffled** | 1 | **0.999** | same | 0.696 |
| **Update order shuffled, exact neighbours** | 0 | **0.995** | same | 0.573 |
| Unseeded, parallel | - | 0.896 | same | 0.694 |

The old optimizer moves points one edge at a time in row order, and later updates see the
results of earlier ones. Randomising only that order, with the graph and initial layout
unchanged, removes both the gradient and the thread shape. Row order is integer order here,
hence the colours. Neither neighbour search nor initialisation is needed for the effect.

The published image has the same kind of threads. That they have the same cause is likely but
not shown: the 2018 version of umap has not been run.

## What clusters mean

About 69 % of the 15 nearest 2D neighbours share a number's cofactor (product of its distinct
primes except the largest), against 4 % by chance. This survives every change above. Part of it
is trivial, since identical rows share a cofactor; the deduplicated run (C8) will show how much.

## The approximate neighbour search shapes the picture

- 4,459 primes lie above N/2 and have no related number. With exact search exactly 4,459 rows
  have no related neighbour; with UMAP's search it is about 9,200. So it misses all relatives of
  roughly 4,700 rows, nearly all of them primes below N/2 (checked row by row at N = 10,000).
- With exact neighbours the detached islands are gone and the layout is one fan of stripes
  (seed 0 only). The islands therefore depend on search error, not just on the data.

## Zero rows

The distance between rows 0 and 1 is defined as 0, and as 1 to every other row. At N = 10,000
the search does not find the pair, so both are placed by arbitrary ties.

## Cost

| N | runtime, seeded (1 core) | peak memory |
|---|---|---|
| 10,000 | 34 s | 354 MB |
| 50,000 | 275 s | 483 MB |
| 100,000 | 336-413 s | 728-746 MB |
| 100,000, unseeded, 8 cores | 46 s | 730 MB |

Seeded runs shared the machine with up to five others. Extrapolated to 1M: roughly 1-2.5 hours
seeded or 10-20 minutes in parallel, and 5-8 GB. Spectral initialisation at 1M is the main
uncertainty.

## Open

- Whether the cofactor clusters and stars survive C1-C3 and deduplication.
- What the stripes in the exact-neighbour layout are.
