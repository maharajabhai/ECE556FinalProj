import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import optim

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.models.agents import MultiAgentSystem
from src.utils.seed import set_seed


def freeze_except_early_exit_heads(model: MultiAgentSystem) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for agent in model.agents.values():
        for head in agent.exits[:-1]:
            for parameter in head.parameters():
                parameter.requires_grad = True


def early_exit_kd_loss(exits, labels, temperature: float, lambda_kd: float) -> torch.Tensor:
    teacher_probs = F.softmax(exits[-1].detach() / temperature, dim=-1)
    losses = []
    for logits in exits[:-1]:
        ce = F.cross_entropy(logits, labels)
        student_log_probs = F.log_softmax(logits / temperature, dim=-1)
        kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature**2)
        losses.append((1.0 - lambda_kd) * ce + lambda_kd * kl)
    return sum(losses) / len(losses)


def run_epoch(model, loader, optimizer, device, temperature: float, lambda_kd: float):
    model.eval()
    for agent in model.agents.values():
        for head in agent.exits[:-1]:
            head.train(optimizer is not None)

    total = 0
    loss_sum = 0.0
    early_correct = 0
    middle_correct = 0
    final_correct = 0
    for batch in loader:
        labels = batch["label"].to(device)
        inputs = {view: batch[view].to(device) for view in model.views}
        with torch.set_grad_enabled(optimizer is not None):
            outputs = model(inputs)
            loss = sum(early_exit_kd_loss(exits, labels, temperature, lambda_kd) for exits in outputs.values())
            loss = loss / len(outputs)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        early_logits = torch.stack([exits[0] for exits in outputs.values()], dim=0).mean(dim=0)
        middle_logits = torch.stack([exits[1] for exits in outputs.values()], dim=0).mean(dim=0)
        final_logits = torch.stack([exits[-1] for exits in outputs.values()], dim=0).mean(dim=0)
        early_correct += (early_logits.argmax(dim=-1) == labels).sum().item()
        middle_correct += (middle_logits.argmax(dim=-1) == labels).sum().item()
        final_correct += (final_logits.argmax(dim=-1) == labels).sum().item()
        loss_sum += loss.item() * labels.size(0)
        total += labels.size(0)

    return {
        "loss": loss_sum / total,
        "early_ensemble_acc": early_correct / total,
        "middle_ensemble_acc": middle_correct / total,
        "final_ensemble_acc": final_correct / total,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune early-exit heads from frozen final-exit teachers.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/agents.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=4000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--lambda-kd", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="outputs/checkpoints/agents_early_exit_finetuned.pt")
    args = parser.parse_args()

    set_seed()
    dm = SpeechCommandsDataModule(batch_size=args.batch_size, train_limit=args.train_limit, val_limit=args.val_limit)
    dm.setup()

    model = MultiAgentSystem(num_classes=len(CLASS_NAMES)).to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device)["model"])
    freeze_except_early_exit_heads(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    best = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, dm.train_dataloader(), optimizer, args.device, args.temperature, args.lambda_kd)
        val = run_epoch(model, dm.val_dataloader(), None, args.device, args.temperature, args.lambda_kd)
        score = val["early_ensemble_acc"] + val["middle_ensemble_acc"]
        print(
            f"epoch={epoch} train_loss={train['loss']:.4f} "
            f"val_exit1={val['early_ensemble_acc']:.4f} "
            f"val_exit2={val['middle_ensemble_acc']:.4f} "
            f"val_final={val['final_ensemble_acc']:.4f}"
        )
        if score >= best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": CLASS_NAMES,
                    "epoch": epoch,
                    "val": val,
                    "base_checkpoint": args.checkpoint,
                    "early_exit_finetune": True,
                    "temperature": args.temperature,
                    "lambda_kd": args.lambda_kd,
                },
                out,
            )
            print(f"saved {out}")


if __name__ == "__main__":
    main()
