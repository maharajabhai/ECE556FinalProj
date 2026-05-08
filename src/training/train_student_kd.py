import argparse
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.distillation.aggregation import aggregate_teachers
from src.distillation.losses import kd_loss
from src.distillation.teacher_cache import TeacherCacheDataset
from src.models.student import StudentKWS
from src.utils.seed import set_seed


def epoch(model, loader, optimizer, device, method, temperature, lambda_kd):
    model.train(optimizer is not None)
    total, loss_sum, correct = 0, 0.0, 0
    for batch in loader:
        x = batch["logmel"].to(device)
        y = batch["label"].to(device)
        teachers = batch["teacher_logits"].to(device)
        teacher = aggregate_teachers(teachers, method=method, temperature=temperature)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss = kd_loss(logits, teacher, y, temperature=temperature, lambda_kd=lambda_kd)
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
    parser.add_argument("--method", default="confidence_weighted")
    parser.add_argument("--teacher-cache", default="outputs/checkpoints/train_teachers.pt")
    parser.add_argument("--val-teacher-cache", default="outputs/checkpoints/val_teachers.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=4000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--lambda-kd", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--student-channels", type=int, default=24)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    set_seed()
    dm = SpeechCommandsDataModule(batch_size=args.batch_size, train_limit=args.train_limit, val_limit=args.val_limit)
    dm.setup()
    train_ds = TeacherCacheDataset(dm.train_dataset, args.teacher_cache)
    val_ds = TeacherCacheDataset(dm.validation_dataset, args.val_teacher_cache)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=dm.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=dm.num_workers)

    model = StudentKWS(num_classes=len(CLASS_NAMES), channels=args.student_channels).to(args.device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out = Path(args.out or f"outputs/checkpoints/student_kd_{args.method}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    best = 0.0
    for step in range(1, args.epochs + 1):
        train = epoch(model, train_loader, optimizer, args.device, args.method, args.temperature, args.lambda_kd)
        val = epoch(model, val_loader, None, args.device, args.method, args.temperature, args.lambda_kd)
        print(f"epoch={step} method={args.method} train_loss={train['loss']:.4f} val_acc={val['acc']:.4f}")
        if val["acc"] >= best:
            best = val["acc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": CLASS_NAMES,
                    "method": args.method,
                    "val": val,
                    "student_channels": args.student_channels,
                },
                out,
            )


if __name__ == "__main__":
    main()
