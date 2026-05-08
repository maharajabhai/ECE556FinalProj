from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset

from src.models.agents import MultiAgentSystem, stack_teacher_logits


@torch.no_grad()
def build_teacher_cache(
    model: MultiAgentSystem,
    dataloader: DataLoader,
    output_path: str,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    model.to(device).eval()
    all_logits = []
    all_labels = []
    for batch in dataloader:
        labels = batch["label"].to(device)
        model_batch = {k: v.to(device) for k, v in batch.items() if k in model.views}
        outputs = model(model_batch)
        all_logits.append(stack_teacher_logits(outputs).cpu())
        all_labels.append(labels.cpu())
    cache = {"teacher_logits": torch.cat(all_logits), "labels": torch.cat(all_labels)}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    return cache


class TeacherCacheDataset(Dataset):
    def __init__(self, base_dataset: Dataset, cache_path: str) -> None:
        self.base_dataset = base_dataset
        self.cache = torch.load(cache_path, map_location="cpu")
        if len(self.base_dataset) != len(self.cache["labels"]):
            raise ValueError("Base dataset length does not match teacher cache length")

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.base_dataset[idx]
        item["teacher_logits"] = self.cache["teacher_logits"][idx]
        return item

