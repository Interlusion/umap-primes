# Findings (preliminary, N = 10,000 only)

Nothing here has been checked at 100k or 1M yet.

## Setup

umap-learn 0.6.1 with `compatibility_layout=True`, i.e. its 0.5.x pipeline. Since 0.6 the
package also has a new pipeline (Adam, hard negative sampling, recursive initialisation);
`init='auto'` means spectral only in the compatibility pipeline. All parameters are pinned
in `embed.py`.

## Observations

1. **Clusters follow the cofactor.** Among the 15 nearest 2D neighbours of a point, 61-64 %
   share its cofactor (product of distinct primes except the largest), against 7 % by
   chance (3 seeds).
2. **The smooth index gradient is a storage-order artifact.** The numbers 2p (p > N/4) form
   a thread that runs smoothly from small to large. Shuffling the rows before embedding
   removes the gradient; the thread is then ordered by shuffled storage position instead.
   Order score (mean rank gap between 2D neighbours, 0 = ordered, 1 = random), 2 seeds:

   | | by integer | by storage position |
   |---|---|---|
   | Integer order | 0.07, 0.08 | same thing |
   | Rows shuffled | 1.02, 1.00 | 0.03, 0.06 |

   Clustering by cofactor survives the shuffle (62-63 %). Shuffling columns changes nothing.
3. **The approximate search misses real neighbours.** 519 of the 669 primes p <= N/2 have
   related numbers (2p, 3p, ...), but the search returns none of them. Together with the 560
   primes above N/2, which have none, most primes are placed by arbitrary ties.
4. **Zero rows.** The distance between rows 0 and 1 is defined as 0, and as 1 to every other
   row. The search does not find the pair, so both are placed by arbitrary ties.

## Open

- Why storage order becomes position along the thread: neighbour search, initialisation or
  layout updates. Exact neighbours and random initialisation will separate these.
- Whether the gradient in the published 1M image has the same cause.
