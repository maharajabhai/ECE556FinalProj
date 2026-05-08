import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.distillation.teacher_cache import build_teacher_cache
from src.evaluation.metrics import accuracy_from_logits, confidence_correctness, expected_calibration_error
from src.models.agents import MultiAgentSystem
from src.models.policy import heuristic_policy


@torch.no_grad()
def collect(model, loader, device):
    rows = []
    policy_rows = []
    for batch in loader:
        labels = batch["label"].to(device)
        inputs = {view: batch[view].to(device) for view in model.views}
        outputs = model(inputs)
        for agent_name, exits in outputs.items():
            for depth, logits in enumerate(exits, start=1):
                cc = confidence_correctness(logits, labels)
                rows.append(
                    {
                        "agent": agent_name,
                        "exit_depth": depth,
                        "accuracy": cc["accuracy"],
                        "mean_confidence": cc["mean_confidence"],
                        "correct_confidence": cc["correct_confidence"],
                        "incorrect_confidence": cc["incorrect_confidence"],
                        "ece": expected_calibration_error(logits, labels),
                        "latency_proxy": depth,
                    }
                )
        final_avg = torch.stack([exits[-1] for exits in outputs.values()], dim=0).mean(dim=0)
        heuristic_logits, stats = heuristic_policy(outputs)
        policy_rows.extend(
            [
                {"policy": "always_final_average", "accuracy": accuracy_from_logits(final_avg, labels), "avg_exits_used": 3.0, "compute_proxy": 9.0, "latency_proxy": 3.0},
                {"policy": "confidence_defer", "accuracy": accuracy_from_logits(heuristic_logits, labels), **stats},
            ]
        )
    return pd.DataFrame(rows), pd.DataFrame(policy_rows)


def plot_outputs(agent_df, policy_df, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    avg = agent_df.groupby(["agent", "exit_depth"], as_index=False).mean(numeric_only=True)
    for agent, sub in avg.groupby("agent"):
        plt.plot(sub["exit_depth"], sub["accuracy"], marker="o", label=agent)
    plt.xlabel("Exit depth")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs exit depth")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "accuracy_vs_exit_depth.png", dpi=160)
    plt.close()

    plt.scatter(agent_df["mean_confidence"], agent_df["accuracy"], c=agent_df["exit_depth"])
    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.title("Confidence vs correctness")
    plt.colorbar(label="Exit depth")
    plt.tight_layout()
    plt.savefig(fig_dir / "confidence_vs_correctness.png", dpi=160)
    plt.close()

    pavg = policy_df.groupby("policy", as_index=False).mean(numeric_only=True)
    plt.scatter(pavg["latency_proxy"], pavg["accuracy"])
    for _, row in pavg.iterrows():
        plt.annotate(row["policy"], (row["latency_proxy"], row["accuracy"]))
    plt.xlabel("Latency proxy")
    plt.ylabel("Accuracy")
    plt.title("Policy accuracy vs latency proxy")
    plt.tight_layout()
    plt.savefig(fig_dir / "policy_accuracy_vs_latency.png", dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoints/agents.pt")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=4000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--cache-teachers", action="store_true")
    parser.add_argument("--cache-out", default="outputs/checkpoints/val_teachers.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dm = SpeechCommandsDataModule(
        batch_size=args.batch_size,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
    )
    dm.setup()
    loader = {"train": dm.train_dataloader, "val": dm.val_dataloader, "test": dm.test_dataloader}[args.split]()
    model = MultiAgentSystem(num_classes=len(CLASS_NAMES)).to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device)["model"])
    model.eval()

    if args.cache_teachers:
        build_teacher_cache(model, loader, args.cache_out, args.device)
        print(f"saved teacher cache to {args.cache_out}")

    agent_df, policy_df = collect(model, loader, args.device)
    out_dir = Path("outputs/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    agent_df.to_csv(out_dir / f"agent_exit_{args.split}.csv", index=False)
    policy_df.to_csv(out_dir / f"policy_{args.split}.csv", index=False)
    plot_outputs(agent_df, policy_df, Path("outputs/figures"))
    print(agent_df.groupby(["agent", "exit_depth"]).mean(numeric_only=True)[["accuracy", "mean_confidence", "ece"]])
    print(policy_df.groupby("policy").mean(numeric_only=True))


if __name__ == "__main__":
    main()

