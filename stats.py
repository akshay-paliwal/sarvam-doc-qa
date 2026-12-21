"""Small statistics helpers for reporting eval results honestly.

With ~100 questions, a point estimate like "93%" hides a wide plausible range, so every
rate in the reports is shown with a Wilson score interval. Comparisons between two
conditions run on the *same* questions (English vs Hindi, oracle vs retrieval) use an exact
McNemar test on the discordant pairs, which is the correct paired test for binary outcomes.
"""

import math

import numpy as np
from scipy.stats import binomtest


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson score interval for k successes in n trials. Returns (low, high)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fmt_rate(k: int, n: int) -> str:
    """'28/30 (93%, 95% CI 79-98%)'"""
    if n == 0:
        return "0/0 (n/a)"
    low, high = wilson_interval(k, n)
    return f"{k}/{n} ({k / n:.0%}, 95% CI {low:.0%}-{high:.0%})"


def mcnemar_exact(a_correct: list, b_correct: list) -> dict:
    """Exact McNemar test for two conditions scored on the same items.

    a_correct / b_correct are parallel lists of booleans. Only the discordant pairs carry
    information: `a_only` (A right, B wrong) vs `b_only` (B right, A wrong). Under the null
    of no difference, each discordant pair is a fair coin flip.
    """
    if len(a_correct) != len(b_correct):
        raise ValueError("conditions must be scored on the same items")
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if b and not a)
    discordant = a_only + b_only
    p = binomtest(a_only, discordant, 0.5).pvalue if discordant else 1.0
    return {"a_only": a_only, "b_only": b_only, "discordant": discordant, "p_value": p}


def mean_ci(values: list, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Mean of per-question scores with a 95% percentile-bootstrap interval: (mean, low, high).
    Used for rank metrics (MRR, nDCG, ...), which are averages of per-question numbers rather than
    pass/fail counts. Resampling questions with replacement shows how much the mean could move
    with a different draw of questions; the seed makes the interval reproducible."""
    if not values:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return (float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def fmt_mean(entry) -> str:
    """'0.62 (95% CI 0.45-0.78)' from a (mean, low, high) triple."""
    mean, low, high = entry
    return f"{mean:.2f} (95% CI {low:.2f}-{high:.2f})"
