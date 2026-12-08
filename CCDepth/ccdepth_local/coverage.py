import numpy as np


def eligibility(beta, rows, cols, p, mode="baseline_v1"):
    if mode not in ("baseline_v1", "weak_boundary_v1"):
        raise ValueError("Unknown coverage mode")
    high = beta >= p.highWeight
    original = bool(
        high.sum() >= p.minAnchors
        and max(np.ptp(rows[high]), np.ptp(cols[high])) >= p.minSpanPixels
    )
    weak = bool(
        not original
        and mode == "weak_boundary_v1"
        and np.any(np.isfinite(beta) & (beta > 0))
    )
    return (original or weak, weak)
