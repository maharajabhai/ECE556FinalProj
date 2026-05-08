import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.evaluation.evaluate_student import evaluate
from src.evaluation.latency import measure_latency_ms
from src.models.student import StudentKWS
from src.utils.model_size import checkpoint_size_mb, model_profile


def load_student(path: str):
    model = StudentKWS(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", default="outputs/checkpoints/student_ce.pt")
    parser.add_argument("--pruned", default="outputs/checkpoints/student_pruned.pt")
    parser.add_argument("--quantized-script", default="outputs/checkpoints/student_quantized.torchscript.pt")
    parser.add_argument("--test-limit", type=int, default=1000)
    args = parser.parse_args()

    dm = SpeechCommandsDataModule(batch_size=64, train_limit=100, val_limit=100, test_limit=args.test_limit)
    dm.setup()
    loader = dm.test_dataloader()
    example = next(iter(loader))["logmel"][:1]

    rows = []
    for name, path in [("original", args.original), ("pruned", args.pruned)]:
        if not Path(path).exists():
            continue
        model = load_student(path).cpu().eval()
        acc = evaluate(model, loader, "cpu")
        params, size_mb = model_profile(model)
        latency = measure_latency_ms(lambda x: model(x), example)
        rows.append({"variant": name, "accuracy": acc, "params": params, "model_size_mb": size_mb, "latency_ms_cpu_proxy": latency})

    if Path(args.quantized_script).exists():
        qmodel = torch.jit.load(args.quantized_script, map_location="cpu").eval()
        acc = evaluate(qmodel, loader, "cpu")
        latency = measure_latency_ms(lambda x: qmodel(x), example)
        rows.append(
            {
                "variant": "dynamic_quantized",
                "accuracy": acc,
                "params": None,
                "model_size_mb": Path(args.quantized_script).stat().st_size / (1024 * 1024),
                "latency_ms_cpu_proxy": latency,
            }
        )

    df = pd.DataFrame(rows)
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)
    df.to_csv("outputs/logs/compression_eval.csv", index=False)
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    if not df.empty:
        plt.bar(df["variant"], df["latency_ms_cpu_proxy"])
        plt.xticks(rotation=20, ha="right")
        plt.ylabel("Latency (ms, CPU proxy)")
        plt.title("Original vs compressed student latency")
        plt.tight_layout()
        plt.savefig("outputs/figures/original_vs_compressed_latency.png", dpi=160)
        plt.close()
    print(df)


if __name__ == "__main__":
    main()

