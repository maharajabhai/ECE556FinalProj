import argparse
from pathlib import Path

import torch
from torch import optim
import torch.nn.functional as F

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.models.student import StudentKWS
from src.utils.model_size import model_profile
from src.utils.seed import set_seed


def epoch(model, loader, optimizer, device):
    model.train(optimizer is not None)
    total, loss_sum, correct = 0, 0.0, 0
    for batch in loader:
        x = batch["logmel"].to(device)
        y = batch["label"].to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.size(0)
    return {"loss": loss_sum / total, "acc": correct / total}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=4000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--student-channels", type=int, default=24)
    parser.add_argument("--out", default="outputs/checkpoints/student_ce.pt")
    args = parser.parse_args()

    set_seed()
    dm = SpeechCommandsDataModule(batch_size=args.batch_size, train_limit=args.train_limit, val_limit=args.val_limit)
    dm.setup()
    model = StudentKWS(num_classes=len(CLASS_NAMES), channels=args.student_channels).to(args.device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.epochs + 1):
        train = epoch(model, dm.train_dataloader(), optimizer, args.device)
        val = epoch(model, dm.val_dataloader(), None, args.device)
        params, mb = model_profile(model.cpu())
        model.to(args.device)
        print(f"epoch={step} train_loss={train['loss']:.4f} val_acc={val['acc']:.4f} params={params} size_mb={mb:.3f}")
        if val["acc"] >= best:
            best = val["acc"]
            torch.save(
                {"model": model.state_dict(), "classes": CLASS_NAMES, "val": val, "student_channels": args.student_channels},
                out,
            )


if __name__ == "__main__":
    main()
