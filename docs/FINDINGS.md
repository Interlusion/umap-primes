# Findings

N = 100,000 unless stated otherwise. The runs at 1,000,000 have their own section.

## Summary

1. The threads with smooth colour gradients are an **artifact of UMAP's optimizer**. This holds at
   1M too. The published 1M layout also has an order that is not in the data.
2. The clusters are real but known: numbers with the same **cofactor** (product of the distinct
   primes except the largest). They follow directly from how the rows are encoded.
3. Random "fake primes" give the same kind of picture. Nothing found here is specific to the
   actual primes; what matters is their density and the cutoff at N. Over ten draws the real scores
   are what fake primes of the same number would give. At 1M the two pictures are hard to tell
   apart by eye.

## Setup

umap-learn 0.6.1 with `compatibility_layout=True`, i.e. its 0.5.x pipeline, the closest
available match to 2018. Since 0.6 the package also has a new pipeline (Adam, hard negative
sampling, recursive initialisation); `init='auto'` means spectral only in the compatibility
pipeline. All parameters are pinned in `embed.py`.

Scores use one representative per distinct nonzero row, so identical rows cannot inflate them.

- **Kept**: share of the 15 nearest 2D neighbours that are true nearest neighbours, counting
  ties as correct. Rows with fewer than 15 related rows are left out.
- **Same cofactor**: share of 2D neighbours that differ only in the largest prime. *Max* is what
  the matrix allows at best, because small groups cannot fill 15 neighbours.
- **Order**: rank gap in row order between 2D neighbours, 0 = ordered, 1 = random.

## What reproduced

Threads with a smooth colour gradient, detached islands, star-shaped clusters and a diffuse
region containing the primes: the same kinds of shapes as in the published 1M image, at 100,000
and at 1M. The arrangement does not match, see [One million](#one-million).

## The threads

The longest thread is the numbers 2p. For p > N/4 every pair of them is exactly equally far
apart. The data only separates p < N/3, where 3p is also in range, from the rest; within each part
it holds no order (see the stricter test under [One million](#one-million)). Order within this
thread:

| Run | by integer | by storage position |
|---|---|---|
| Faithful, 10 seeds | 0.005-0.039 | same |
| Random initialisation, 3 seeds | 0.039-0.060 | same |
| Exact neighbours, random ties | 0.011 | same |
| Rows shuffled | 0.995 | 0.034 |
| **Update order shuffled**, 2 seeds | **1.005, 0.999** | same |
| **Duplicates removed** | **0.981** | same |

The old optimizer moves points one edge at a time in row order, and later updates see the results
of earlier ones. Randomising only that order, with graph and initial layout unchanged, removes the
gradient and the thread shape. So does removing duplicate rows: threads need both sequential
updates and large groups of copies (16 powers of 2 lie below 100,000, more than `n_neighbors`).

## One million

![1M runs](../figures/million.png)

Left to right: faithful, update order shuffled, fake primes (C9, draw 0). Top: coloured by row
order. Bottom: the ten largest cofactor groups. All runs use seed 0.

Williamson's viewer loads the coordinates of his 1M layout from a
[file](https://johnhw.github.io/umap_primes/data/1e6_pts_2d_int16.npy). It is the layout of his
header image, rotated by 180 degrees, and row i is the integer i: rows with equal primes are close
together only under that numbering. So it can be scored like our own runs.

| 1M layout | Kept (chance) | Same cofactor (chance, max) | Threads? |
|---|---|---|---|
| Published | 0.690 (0.012) | 0.678 (0.028, 0.995) | yes |
| Faithful | 0.673 (0.012) | 0.686 (0.028, 0.995) | yes |
| Update order shuffled | 0.711 (0.012) | 0.726 (0.028, 0.995) | no |
| C9 fake primes, draw 0 | 0.712 (0.016) | 0.727 (0.038, 0.997) | yes |

*Kept* is scored on 20,000 random rows here. At 100,000 this differs from the full score by at
most 0.004.

**Order that cannot come from the data.** Take primes p with exactly the multiples p, 2p, ..., kp
in range. Swapping two of them leaves the matrix unchanged (there is a test for this), so for
c <= k nothing in the data orders the numbers cp by size. Order within such groups, with the
range of 20 random orders of the published layout; the ranges of the other runs are similar:

| Numbers | Count | Published | Faithful | Update order shuffled | Random |
|---|---|---|---|---|---|
| p, N/2 < p | 36,960 | 0.999 | 0.975 | 0.998 | 0.997-1.004 |
| 2p, N/3 < p < N/2 | 12,873 | **0.176** | **0.061** | 0.997 | 0.991-1.006 |
| 2p, N/4 < p < N/3 | 6,621 | **0.255** | **0.082** | 1.001 | 0.988-1.011 |
| 3p, N/4 < p < N/3 | 6,621 | **0.550** | **0.017** | 1.008 | 0.991-1.007 |
| 5p, N/6 < p < N/5 | 2,759 | **0.857** | **0.020** | 1.018 | 0.990-1.025 |
| 6p, N/7 < p < N/6 | 1,973 | **0.065** | **0.031** | 1.006 | 0.984-1.012 |
| 10p, N/11 < p < N/10 | 798 | **0.047** | **0.038** | 0.998 | 0.970-1.020 |

The primes above N/2 have no related number and stay almost unordered in every run. Fake primes
give the same false order: 0.979 for that first group and 0.01-0.10 for the others.
`umap-primes ties` prints all of these.

The published layout orders these numbers by size, so that part of the picture comes from the
method and not from the numbers. In our runs the cause is the update order. That the 2018 version
had the same cause is likely, but would need a run of that version.

**Fake primes.** The C9 layout has every feature of the faithful one: long loops for 2p and 3p,
stars, ring-shaped islands and the diffuse cloud of primes, even in similar places.

**What does not match.** The arrangement. Our 2p and 3p are long loops around the outside; in the
published layout they are mostly compact patches near the centre, and 3p and 5p are ordered less.
The two layouts share 7.5 % of their 2D neighbours (Procrustes distance 0.97). There is only one
seed at 1M, so how much of this is the seed and how much the umap version is unknown.

## Controls

![Default update order](../figures/controls_default.png)
![Random update order](../figures/controls_random_order.png)

Top: coloured by row order. Bottom: the ten largest cofactor groups of each matrix.

| Matrix | Kept (chance) | Same cofactor (chance, max) | Threads? |
|---|---|---|---|
| Real | 0.722 (0.019) | 0.709 (0.042, 0.987) | yes |
| C1 uniform random | 0.006 (0.000) | 0.014 (0.010) | no |
| C1b uniform, 0.24 % | 0.002 (0.000) | 0.000 (0.000) | no |
| C2 columns shuffled | 0.494 (0.004) | 0.309 (0.005, 0.556) | no |
| C3 edge swaps | 0.614 (0.007) | 0.425 (0.006, 0.666) | no |
| C9 fake primes, draw 0 | 0.782 (0.027) | 0.774 (0.058, 0.991) | yes |
| C9 fake primes, draw 1 | 0.696 (0.013) | 0.666 (0.024, 0.975) | yes |

- **C1, C1b** give a disc without clusters. Sparsity alone does not produce the picture. The
  "blobby clusters" of Williamson's random control did not appear at this size; 1M is untested.
- **C2, C3** also show islands, stars and cofactor clusters. By our rule these shapes are not
  evidence of anything about primes. The scores are lower than for the real data, but much of that
  gap is in the input: these matrices have fewer large cofactor groups (see max).
- **C9** draws each m as "prime" with probability 1/ln m and takes the first N products. It shows
  every feature of the real picture, threads included. Ten draws are compared below.
- Zero rows: C1 has 6,954 and C2 has 5,000. Leaving them out changes no score by more than 0.01.
- Spectral initialisation failed and fell back to random for C2, C3, `n_neighbors=3` and `5`. For
  the real data, random initialisation changes the scores by at most 0.03.

### Ten draws of fake primes

The draws differ in their small primes, and this changes how many primes fit below N. Nine of the
ten have fewer than the real 9,592, so their cofactor groups are smaller and the scores lower. A
plain average would make the real primes look special. The comparison is therefore score against
number of primes; this was decided before the scores of draws 2-9 were known.

| Draw | Primes | Kept | Same cofactor |
|---|---|---|---|
| 0 | 11,400 | 0.782 | 0.774 |
| **Real, 10 seeds** | **9,592** | **0.726 (0.720-0.735)** | **0.712 (0.702-0.721)** |
| 2 | 8,740 | 0.709 | 0.692 |
| 3 | 7,683 | 0.713 | 0.691 |
| 9 | 7,361 | 0.689 | 0.668 |
| 8 | 6,826 | 0.627 | 0.595 |
| 1 | 6,363 | 0.696 | 0.666 |
| 7 | 5,947 | 0.684 | 0.650 |
| 4 | 5,795 | 0.653 | 0.623 |
| 5 | 5,420 | 0.660 | 0.623 |
| 6 | 5,313 | 0.678 | 0.641 |

A straight line through the ten draws (correlation 0.82 and 0.87) predicts 0.736 and 0.721 for
9,592 primes. The real primes are 0.009 below both. The 95 % range for a single draw is about
+-0.07, so a smaller difference than that would not be seen. Only draw 0 has more primes than the
real matrix; without it the prediction is 0.717 and 0.706, and the conclusion is the same.

All ten draws also order numbers that their matrix cannot order: 0.02-0.08 for 2p with
N/3 < p < N/2 (0 = ordered, 1 = random).

## Duplicates (C8), linear baseline (C7), initialisation (C6)

![](../figures/dedup_svd_init.png)

- Deduplicated: kept 0.740, same cofactor 0.736. The clusters are not caused by duplicates.
- TruncatedSVD: kept 0.700, same cofactor 0.769, similar to UMAP. It gets there by stacking: the
  60,793 distinct rows fall on only 1,942 positions (3 decimals). The cofactor grouping is thus
  visible to a linear method; UMAP mainly spreads it out.
- Random initialisation: same scores and shapes, different arrangement.

## Stability (C4)

![](../figures/seeds.png)

| Runs | 2D neighbours in common | Procrustes distance |
|---|---|---|
| 10 seeds | 0.155 (0.142-0.166) | 0.50 (0.30-0.79) |
| 3 seeds, random initialisation | 0.135 | 0.93 |
| 2 seeds, update order shuffled | 0.041 | 0.67 |

The kinds of shapes and the cofactor scores are stable (same cofactor 0.70-0.72 over 10 seeds). The
individual neighbours and the positions of the clusters are not. Part of the agreement between
seeds comes from the threads: they repeat because every run stores the rows in the same order.
With shuffled updates it falls from 16 % to 4 %. Many exact ties make low values unsurprising.

## Parameters (C5)

![](../figures/parameters.png)

| | Kept | Same cofactor | Order in 2p thread |
|---|---|---|---|
| `n_neighbors` 3 / 5 / 15 / 30 / 100 | 0.77 / 0.79 / 0.72 / 0.67 / 0.57 | 0.73 / 0.76 / 0.71 / 0.66 / 0.55 | 0.07 / 0.05 / 0.01 / 0.04 / 0.04 |
| `min_dist` 0.02 / 0.1 / 0.5 / 0.95 | 0.73 / 0.72 / 0.63 / 0.56 | 0.71 / 0.71 / 0.64 / 0.57 | 0.01 / 0.01 / 0.02 / 0.07 |

The thread artifact is present at every setting, so stability under parameter changes was no
evidence that the threads are real.

## Named clusters

HDBSCAN (`min_cluster_size=100`) on the faithful run: 96 clusters, 28 % of points unclustered.
Random pairs of numbers have mean distance 0.92.

| Size | Property | Purity | Mean distance inside | Kept |
|---|---|---|---|---|
| 4,990 | 2p | 0.99 | 0.51 | 0.98 |
| 3,483 | 3p | 0.98 | 0.52 | 0.97 |
| 2,079 | 5p | 0.90 | 0.59 | 0.92 |
| 1,779 | 6p | 0.99 | 0.34 | 1.00 |
| 1,093 | 10p | 0.99 | 0.34 | 0.99 |

("2p" means cofactor 2, i.e. 2^a p^b.) Members are true neighbours in the original space. Several
other clusters of about 1,000 points have no dominant cofactor and keep only 0.27-0.54 of the
true neighbours; one has a mean inside distance of 0.97, so its members are mostly unrelated.
These should not be interpreted.

## The approximate neighbour search shapes the picture

- 4,459 primes lie above N/2 and have no related number. With exact search exactly 4,459 rows
  have no related neighbour; with UMAP's search it is about 9,200. So it misses all relatives of
  roughly 4,700 rows, nearly all of them primes below N/2 (checked row by row at N = 10,000).
- With exact neighbours and random ties the detached islands are gone and the layout is one fan of
  stripes (seed 0 only). It scores lower (kept 0.53, same cofactor 0.50).

## Zero rows

The distance between rows 0 and 1 is defined as 0, and as 1 to every other row. At N = 10,000 the
search does not find the pair, so both are placed by arbitrary ties.

## Cost

| N | runtime, seeded (1 core) | peak memory |
|---|---|---|
| 10,000 | 34 s | 354 MB |
| 50,000 | 275 s | 483 MB |
| 100,000 | 336-430 s | about 740 MB |
| 100,000, unseeded, 8 cores | 46 s | 730 MB |
| 1,000,000 | 47-60 min | 10.2 GB |

Seeded 100,000 runs shared the machine with up to six others, the 1M runs with at most one.
Memory at 1M peaks after about ten minutes and then falls below 3 GB. Spectral initialisation
worked at 1M without warnings. An unseeded parallel run mostly loses the thread order (0.90 at
100,000), so it will not look like the original.

## Open

- What the stripes in the exact-neighbour layout are, and why that layout scores lower.
- Whether the order in the published layout comes from the update order, as in our runs, and why its
  2p and 3p are patches and not loops (both need a 2018 version of umap).
- All null models rest on one embedding seed each, and C1, C2 and C3 on one draw each.
- Whether real and fake primes differ by less than about 0.07 in these scores.
- 1M rests on one seed and one C9 draw. C1, C2 and C3 have not been run at that size.
