from dataclasses import dataclass
from typing import Dict, List

import torch
from torch import nn

from .early_exit import EarlyExitCNN


AGENT_VIEWS = ["mfcc", "logmel", "delta_mfcc"]


@dataclass
class TeacherOutput:
    agent_id: int
    agent_name: str
    exit_depth: int
    logits: torch.Tensor
    confidence: torch.Tensor
    entropy: torch.Tensor


class MultiAgentSystem(nn.Module):
    def __init__(self, num_classes: int = 10, base_channels: int = 32, views=None) -> None:
        super().__init__()
        self.views = views or AGENT_VIEWS
        self.agents = nn.ModuleDict(
            {view: EarlyExitCNN(in_channels=1, num_classes=num_classes, base_channels=base_channels) for view in self.views}
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        return {view: agent(batch[view].float()) for view, agent in self.agents.items()}

    @torch.no_grad()
    def teacher_outputs(self, batch: Dict[str, torch.Tensor]) -> List[TeacherOutput]:
        outputs = self.forward(batch)
        teachers = []
        for agent_id, (agent_name, exits) in enumerate(outputs.items()):
            for exit_idx, logits in enumerate(exits):
                probs = logits.softmax(dim=-1)
                confidence = probs.max(dim=-1).values
                entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1)
                teachers.append(
                    TeacherOutput(
                        agent_id=agent_id,
                        agent_name=agent_name,
                        exit_depth=exit_idx + 1,
                        logits=logits,
                        confidence=confidence,
                        entropy=entropy,
                    )
                )
        return teachers


def stack_teacher_logits(outputs: Dict[str, List[torch.Tensor]]) -> torch.Tensor:
    return torch.stack([logits for exits in outputs.values() for logits in exits], dim=1)

