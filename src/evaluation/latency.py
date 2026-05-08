import time
from typing import Callable

import torch


@torch.no_grad()
def measure_latency_ms(
    fn: Callable[[torch.Tensor], torch.Tensor],
    example: torch.Tensor,
    warmup: int = 10,
    runs: int = 50,
) -> float:
    for _ in range(warmup):
        fn(example)
    start = time.perf_counter()
    for _ in range(runs):
        fn(example)
    end = time.perf_counter()
    return (end - start) * 1000.0 / runs


def exit_latency_proxy(exit_depth: int, active_agents: int = 1) -> float:
    return float(exit_depth * active_agents)

