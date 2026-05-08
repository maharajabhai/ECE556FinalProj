import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.evaluation.latency import measure_latency_ms
from src.models.student import StudentKWS
from src.utils.model_size import model_profile


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for batch in loader:
        x = batch["logmel"].to(device)
        y = batch["label"].to(device)
        logits = model(x)
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", default=["outputs/checkpoints/student_ce.pt"])
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dm = SpeechCommandsDataModule(batch_size=args.batch_size, train_limit=100, val_limit=100, test_limit=args.test_limit)
    dm.setup()
    loader = dm.test_dataloader()
    names = args.names or [Path(p).stem for p in args.checkpoints]
    rows = []
    for name, ckpt in zip(names, args.checkpoints):
        checkpoint = torch.load(ckpt, map_location=args.device)
        channels = int(checkpoint.get("student_channels", 24))
        model = StudentKWS(num_classes=len(CLASS_NAMES), channels=channels).to(args.device)
        model.load_state_dict(checkpoint["model"])
        acc = evaluate(model, loader, args.device)
        params, size_mb = model_profile(model.cpu())
        example = next(iter(loader))["logmel"][:1]
        latency = measure_latency_ms(lambda x: model(x), example)
        rows.append(
            {
                "method": name,
                "accuracy": acc,
                "student_channels": channels,
                "params": params,
                "model_size_mb": size_mb,
                "latency_ms_cpu_proxy": latency,
            }
        )

    df = pd.DataFrame(rows)
    out_dir = Path("outputs/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "student_eval.csv", index=False)
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.bar(df["method"], df["accuracy"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Teacher aggregation method vs student accuracy")
    plt.tight_layout()
    plt.savefig(fig_dir / "aggregation_vs_student_accuracy.png", dpi=160)
    plt.close()

    plt.scatter(df["model_size_mb"], df["accuracy"])
    for _, row in df.iterrows():
        plt.annotate(row["method"], (row["model_size_mb"], row["accuracy"]))
    plt.xlabel("Model size (MB)")
    plt.ylabel("Accuracy")
    plt.title("Student accuracy vs model size")
    plt.tight_layout()
    plt.savefig(fig_dir / "student_accuracy_vs_model_size.png", dpi=160)
    plt.close()

    print(df)


if __name__ == "__main__":
    main()
