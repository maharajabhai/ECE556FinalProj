from typing import Literal, Optional

import torch


AggregationMethod = Literal[
    "single_best",
    "uniform",
    "final_exit",
    "confidence_weighted",
    "entropy_weighted",
    "topk_confidence",
    "policy_selected",
]


def _teacher_confidence(teacher_logits: torch.Tensor) -> torch.Tensor:
    probs = teacher_logits.softmax(dim=-1)
    return probs.max(dim=-1).values


def _teacher_entropy(teacher_logits: torch.Tensor) -> torch.Tensor:
    probs = teacher_logits.softmax(dim=-1)
    return -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1)


def aggregate_teachers(
    teacher_logits: torch.Tensor,
    method: AggregationMethod = "confidence_weighted",
    num_agents: int = 3,
    exits_per_agent: int = 3,
    temperature: float = 1.0,
    top_k: int = 3,
    policy_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Aggregate [batch, teachers, classes] logits into one teacher distribution."""
    if teacher_logits.dim() != 3:
        raise ValueError("teacher_logits must have shape [batch, teachers, classes]")

    batch, num_teachers, _ = teacher_logits.shape
    if method == "single_best":
        selected = teacher_logits[:, exits_per_agent - 1 : exits_per_agent, :]
        return selected.squeeze(1)

    if method == "final_exit":
        final_indices = torch.arange(exits_per_agent - 1, num_teachers, exits_per_agent, device=teacher_logits.device)
        return teacher_logits.index_select(1, final_indices).mean(dim=1)

    if method == "uniform":
        return teacher_logits.mean(dim=1)

    if method == "policy_selected":
        if policy_mask is None:
            raise ValueError("policy_selected aggregation requires policy_mask")
        weights = policy_mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return torch.bmm(weights.unsqueeze(1), teacher_logits).squeeze(1)

    confidence = _teacher_confidence(teacher_logits)
    if method == "confidence_weighted":
        weights = torch.softmax(confidence / max(temperature, 1e-6), dim=1)
        return torch.bmm(weights.unsqueeze(1), teacher_logits).squeeze(1)

    if method == "entropy_weighted":
        entropy = _teacher_entropy(teacher_logits)
        weights = torch.softmax(-entropy / max(temperature, 1e-6), dim=1)
        return torch.bmm(weights.unsqueeze(1), teacher_logits).squeeze(1)

    if method == "topk_confidence":
        k = min(top_k, num_teachers)
        indices = confidence.topk(k=k, dim=1).indices
        gathered = teacher_logits.gather(1, indices.unsqueeze(-1).expand(batch, k, teacher_logits.size(-1)))
        weights = confidence.gather(1, indices).softmax(dim=1)
        return torch.bmm(weights.unsqueeze(1), gathered).squeeze(1)

    raise ValueError(f"Unknown aggregation method: {method}")


def teacher_probabilities(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return torch.softmax(logits / temperature, dim=-1)

