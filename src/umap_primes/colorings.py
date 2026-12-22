"""Per-integer values used to colour the plots."""

import numpy as np

from .sieve import big_omega, largest_prime_factor, omega, primes_below, radical


def is_prime(n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.int8)
    out[primes_below(n)] = 1
    return out


def cofactor(n: int) -> np.ndarray:
    """rad(m) / P(m): the product of all distinct primes of m except the largest.

    1 for prime powers, 2 for 2^a * p^b, 6 for 2^a * 3^b * p^c, and so on.
    """
    return radical(n) // largest_prime_factor(n)


def parity(n: int) -> np.ndarray:
    return np.arange(n) % 2


def mobius(n: int) -> np.ndarray:
    """mu(m): 0 if a square divides m, else (-1)^omega(m). mu(0) is set to 0."""
    small = omega(n)
    out = np.where(small == big_omega(n), 1 - 2 * (small % 2), 0)
    out[0] = 0
    return out


def liouville(n: int) -> np.ndarray:
    """lambda(m) = (-1)^Omega(m). lambda(0) is set to 0."""
    out = 1 - 2 * (big_omega(n) % 2)
    out[0] = 0
    return out


def log_largest_prime(n: int) -> np.ndarray:
    return np.log10(largest_prime_factor(n))


COLORINGS = {
    "index": np.arange,
    "omega": omega,
    "big_omega": big_omega,
    "log_largest_prime": log_largest_prime,
    "parity": parity,
    "is_prime": is_prime,
    "mobius": mobius,
    "liouville": liouville,
    "cofactor": cofactor,
}
CATEGORICAL = set(COLORINGS) - {"index", "log_largest_prime"}
