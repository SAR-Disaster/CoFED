from __future__ import annotations
from typing import TYPE_CHECKING, overload
import numpy as np

if TYPE_CHECKING:
    import torch


def foreground_probability(logits: torch.Tensor) -> torch.Tensor:
    return logits.double().softmax(dim=1)[:, 1]


@overload
def threshold_probability(
    probabilities: np.ndarray, threshold: float
) -> np.ndarray: ...


@overload
def threshold_probability(
    probabilities: torch.Tensor, threshold: float
) -> torch.Tensor: ...


def threshold_probability(
    probabilities: np.ndarray | torch.Tensor, threshold: float
) -> np.ndarray | torch.Tensor:
    comparison_threshold = np.float64(threshold)
    if isinstance(probabilities, np.ndarray):
        return probabilities.astype(np.float64, copy=False) >= comparison_threshold
    probability = probabilities.double()
    return probability >= probability.new_tensor(float(comparison_threshold))
