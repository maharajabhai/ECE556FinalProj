import argparse
from pathlib import Path

import torch
from torch.nn.utils import prune

from src.data.speech_commands import CLASS_NAMES
from src.models.student import StudentKWS
from src.utils.model_size import model_profile


def prune_student(model: torch.nn.Module, amount: float = 0.25) -> torch.nn.Module:
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoints/student_ce.pt")
    parser.add_argument("--amount", type=float, default=0.25)
    parser.add_argument("--out", default="outputs/checkpoints/student_pruned.pt")
    args = parser.parse_args()
    model = StudentKWS(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model"])
    model = prune_student(model, args.amount)
    params, size_mb = model_profile(model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "classes": CLASS_NAMES, "pruned_amount": args.amount}, args.out)
    print(f"saved {args.out} params={params} dense_checkpoint_size_mb={size_mb:.3f}")


if __name__ == "__main__":
    main()

