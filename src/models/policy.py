from enum import IntEnum
from typing import Dict, List, Tuple

import torch
from torch import nn


class Action(IntEnum):
    EXIT_NOW = 0
    CONTINUE = 1
    DEFER = 2


class ExitPolicy(nn.Module):
    """Lightweight pi(a | o) for confidence, entropy, depth, and top probabilities."""

    def __init__(self, input_dim: int = 6, hidden_dim: int = 32, num_actions: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def policy_observation(logits: torch.Tensor, exit_depth: int, max_depth: int = 3) -> torch.Tensor:
    probs = logits.softmax(dim=-1)
    top2 = probs.topk(k=2, dim=-1).values
    confidence = top2[:, :1]
    margin = (top2[:, :1] - top2[:, 1:2]).clamp_min(0.0)
    entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1, keepdim=True)
    depth = torch.full_like(confidence, float(exit_depth) / float(max_depth))
    return torch.cat([confidence, entropy, depth, margin, top2], dim=-1)


@torch.no_grad()
def heuristic_policy(
    outputs: Dict[str, List[torch.Tensor]],
    confidence_threshold: float = 0.85,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Dec-POMDP-style fixed policy with exit, continue, and defer behavior."""
    final_candidates = []
    exits_used = []
    for exits in outputs.values():
        chosen = exits[-1]
        chosen_depth = len(exits)
        for depth, logits in enumerate(exits, start=1):
            conf = logits.softmax(dim=-1).max(dim=-1).values
            confident = conf >= confidence_threshold
            if confident.float().mean().item() > 0.5 or depth == len(exits):
                chosen = logits
                chosen_depth = depth
                break
        final_candidates.append(chosen)
        exits_used.append(chosen_depth)

    preds = [logits.argmax(dim=-1) for logits in final_candidates]
    stacked_preds = torch.stack(preds, dim=1)
    disagree = (stacked_preds != stacked_preds[:, :1]).any(dim=1)

    avg_logits = torch.stack(final_candidates, dim=0).mean(dim=0)
    first_logits = final_candidates[0]
    logits = torch.where(disagree[:, None], avg_logits, first_logits)
    stats = {
        "avg_exits_used": float(sum(exits_used)) / max(1, len(exits_used)),
        "compute_proxy": float(sum(exits_used)),
        "latency_proxy": float(max(exits_used)),
        "defer_rate": disagree.float().mean().item(),
    }
    return logits, stats


def reinforce_loss(log_probs: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    rewards = (rewards - rewards.mean()) / rewards.std().clamp_min(1e-6)
    return -(log_probs * rewards.detach()).mean()

