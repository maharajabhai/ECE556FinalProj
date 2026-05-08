from typing import Dict

import torch


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == labels).float().mean().item()


def confidence_correctness(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    probs = logits.softmax(dim=-1)
    confidence, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    return {
        "accuracy": correct.mean().item(),
        "mean_confidence": confidence.mean().item(),
        "correct_confidence": confidence[correct.bool()].mean().item() if correct.any() else 0.0,
        "incorrect_confidence": confidence[(1 - correct).bool()].mean().item() if (1 - correct).any() else 0.0,
    }


def expected_calibration_error(logits: torch.Tensor, labels: torch.Tensor, bins: int = 10) -> float:
    probs = logits.softmax(dim=-1)
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    ece = torch.zeros((), device=logits.device)
    for low in torch.linspace(0, 1, bins + 1, device=logits.device)[:-1]:
        high = low + 1.0 / bins
        mask = (conf > low) & (conf <= high)
        if mask.any():
            ece += mask.float().mean() * (correct[mask].mean() - conf[mask].mean()).abs()
    return ece.item()

