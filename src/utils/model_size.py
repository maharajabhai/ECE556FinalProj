import os
import tempfile
from typing import Tuple

import torch


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def checkpoint_size_mb(model: torch.nn.Module) -> float:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
        path = tmp.name
    try:
        torch.save(model.state_dict(), path)
        return os.path.getsize(path) / (1024 * 1024)
    finally:
        if os.path.exists(path):
            os.remove(path)


def model_profile(model: torch.nn.Module) -> Tuple[int, float]:
    return count_parameters(model), checkpoint_size_mb(model)

