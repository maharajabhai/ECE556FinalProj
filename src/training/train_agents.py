import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import optim

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.models.agents import MultiAgentSystem
from src.models.early_exit import exit_loss
from src.utils.seed import set_seed


def self_distillation_loss(exits, temperature: float) -> torch.Tensor:
    if len(exits) < 2:
        return torch.zeros((), device=exits[-1].device)
    teacher_probs = F.softmax(exits[-1].detach() / temperature, dim=-1)
    losses = []
    for student_logits in exits[:-1]:
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        losses.append(F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature**2))
    return sum(losses) / len(losses)


def run_epoch(model, loader, optimizer, device, self_distill_lambda: float = 0.0, self_distill_temperature: float = 3.0):
    model.train(optimizer is not None)
    total_loss = 0.0
    total_supervised_loss = 0.0
    total_self_distill_loss = 0.0
    total = 0
    correct_final = 0
    for batch in loader:
        labels = batch["label"].to(device)
        inputs = {view: batch[view].to(device) for view in model.views}
        with torch.set_grad_enabled(optimizer is not None):
            outputs = model(inputs)
            supervised_loss = sum(exit_loss(exits, labels) for exits in outputs.values()) / len(outputs)
            if self_distill_lambda > 0:
                distill_loss = sum(
                    self_distillation_loss(exits, self_distill_temperature) for exits in outputs.values()
                ) / len(outputs)
                loss = supervised_loss + self_distill_lambda * distill_loss
            else:
                distill_loss = torch.zeros((), device=labels.device)
                loss = supervised_loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_supervised_loss += supervised_loss.item() * labels.size(0)
        total_self_distill_loss += distill_loss.item() * labels.size(0)
        final_logits = torch.stack([exits[-1] for exits in outputs.values()], dim=0).mean(dim=0)
        correct_final += (final_logits.argmax(dim=-1) == labels).sum().item()
        total += labels.size(0)
    return {
        "loss": total_loss / total,
        "supervised_loss": total_supervised_loss / total,
        "self_distill_loss": total_self_distill_loss / total,
        "final_ensemble_acc": correct_final / total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=4000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="outputs/checkpoints/agents.pt")
    parser.add_argument("--self-distill-lambda", type=float, default=0.0)
    parser.add_argument("--self-distill-temperature", type=float, default=3.0)
    args = parser.parse_args()

    set_seed()
    dm = SpeechCommandsDataModule(batch_size=args.batch_size, train_limit=args.train_limit, val_limit=args.val_limit)
    dm.setup()
    model = MultiAgentSystem(num_classes=len(CLASS_NAMES)).to(args.device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(
            model,
            dm.train_dataloader(),
            optimizer,
            args.device,
            args.self_distill_lambda,
            args.self_distill_temperature,
        )
        val = run_epoch(
            model,
            dm.val_dataloader(),
            None,
            args.device,
            args.self_distill_lambda,
            args.self_distill_temperature,
        )
        print(
            f"epoch={epoch} train_loss={train['loss']:.4f} "
            f"train_self_kd={train['self_distill_loss']:.4f} "
            f"val_acc={val['final_ensemble_acc']:.4f}"
        )
        if val["final_ensemble_acc"] >= best:
            best = val["final_ensemble_acc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": CLASS_NAMES,
                    "epoch": epoch,
                    "val": val,
                    "self_distill_lambda": args.self_distill_lambda,
                    "self_distill_temperature": args.self_distill_temperature,
                },
                out,
            )
            print(f"saved {out}")


if __name__ == "__main__":
    main()
