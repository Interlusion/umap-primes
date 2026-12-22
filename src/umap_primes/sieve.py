"""Prime sieve and the number-theoretic arrays derived from it."""

import numpy as np


def primes_below(n: int) -> np.ndarray:
    """All primes p < n, ascending."""
    is_prime = np.ones(max(n, 2), dtype=bool)
    is_prime[:2] = False
    for i in range(2, int(n**0.5) + 1):
        if is_prime[i]:
            is_prime[i * i :: i] = False
    return np.flatnonzero(is_prime[:n])


def omega(n: int) -> np.ndarray:
    """Number of distinct prime factors of 0..n-1 (0 for the integers 0 and 1)."""
    out = np.zeros(n, dtype=np.int8)
    for p in primes_below(n):
        out[p::p] += 1
    return out


def big_omega(n: int) -> np.ndarray:
    """Number of prime factors of 0..n-1 counted with multiplicity (0 for 0 and 1)."""
    out = np.zeros(n, dtype=np.int8)
    for p in primes_below(n):
        power = p
        while power < n:
            out[power::power] += 1
            power *= p
    return out


def radical(n: int) -> np.ndarray:
    """Product of distinct prime factors of 0..n-1. Equal radical means equal matrix row.

    0 is given radical 1 because its row, like that of 1, is all zero.
    """
    out = np.ones(n, dtype=np.int64)
    for p in primes_below(n):
        out[p::p] *= p
    return out


def largest_prime_factor(n: int) -> np.ndarray:
    """Largest prime factor of 0..n-1 (1 for the integers 0 and 1)."""
    out = np.ones(n, dtype=np.int64)
    for p in primes_below(n):  # ascending, so the last write is the largest
        out[p::p] = p
    return out
