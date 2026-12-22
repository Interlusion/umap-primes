"""Per-integer values used to colour the plots."""

import numpy as np

from .sieve import largest_prime_factor, omega, primes_below, radical


def is_prime(n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.int8)
    out[primes_below(n)] = 1
    return out


def cofactor(n: int) -> np.ndarray:
    """rad(m) / P(m): the product of all distinct primes of m except the largest.

    1 for prime powers, 2 for 2^a * p^b, 6 for 2^a * 3^b * p^c, and so on.
    """
    return radical(n) // largest_prime_factor(n)


COLORINGS = {
    "index": np.arange,
    "omega": omega,
    "is_prime": is_prime,
    "cofactor": cofactor,
}
CATEGORICAL = {"omega", "is_prime", "cofactor"}
