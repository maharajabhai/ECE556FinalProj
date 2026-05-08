import argparse
import glob
import os
import platform
import resource
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.speech_commands import CLASS_NAMES, SpeechCommandsDataModule
from src.evaluation.evaluate_student import evaluate
from src.models.student import StudentKWS
from src.utils.model_size import model_profile


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _battery_capacity_percent() -> Optional[float]:
    for path in glob.glob("/sys/class/power_supply/BAT*/capacity"):
        try:
            return float(Path(path).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return None


def _file_size_mb(path: str) -> float:
    return Path(path).stat().st_size / (1024 * 1024)


def load_model(path: str, model_kind: str) -> Tuple[torch.nn.Module, Optional[int], float]:
    if model_kind == "torchscript":
        model = torch.jit.load(path, map_location="cpu").eval()
        return model, None, _file_size_mb(path)

    model = StudentKWS(num_classes=len(CLASS_NAMES))
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    params, size_mb = model_profile(model)
    return model, params, size_mb


@torch.no_grad()
def measure_latency_distribution_ms(
    fn: Callable[[torch.Tensor], torch.Tensor],
    example: torch.Tensor,
    warmup: int,
    runs: int,
) -> Dict[str, float]:
    for _ in range(warmup):
        fn(example)

    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(example)
        latencies.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "latency_mean_ms": float(arr.mean()),
        "latency_median_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
        "latency_p99_ms": float(np.percentile(arr, 99)),
        "latency_min_ms": float(arr.min()),
        "latency_max_ms": float(arr.max()),
    }


@torch.no_grad()
def measure_throughput(
    fn: Callable[[torch.Tensor], torch.Tensor],
    batch: torch.Tensor,
    warmup: int,
    runs: int,
) -> Dict[str, float]:
    for _ in range(warmup):
        fn(batch)

    samples = batch.size(0) * runs
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    for _ in range(runs):
        fn(batch)
    cpu_seconds = time.process_time() - start_cpu
    wall_seconds = time.perf_counter() - start_wall
    cores = os.cpu_count() or 1
    cpu_efficiency = cpu_seconds / max(wall_seconds * cores, 1e-9)

    return {
        "throughput_samples_per_sec": samples / max(wall_seconds, 1e-9),
        "benchmark_wall_seconds": wall_seconds,
        "process_cpu_seconds": cpu_seconds,
        "cpu_efficiency_fraction": cpu_efficiency,
        "cpu_efficiency_percent": cpu_efficiency * 100.0,
        "cpu_cores_visible": float(cores),
    }


def _battery_metrics(
    wall_seconds: float,
    battery_start: Optional[float],
    battery_end: Optional[float],
    power_watts: Optional[float],
) -> Dict[str, Optional[float]]:
    if battery_start is None:
        battery_start = _battery_capacity_percent()
    if battery_end is None:
        battery_end = _battery_capacity_percent()

    energy_wh = None
    if power_watts is not None:
        energy_wh = power_watts * wall_seconds / 3600.0

    battery_drop = None
    if battery_start is not None and battery_end is not None:
        battery_drop = battery_start - battery_end

    return {
        "battery_start_percent": battery_start,
        "battery_end_percent": battery_end,
        "battery_drop_percent": battery_drop,
        "external_power_watts": power_watts,
        "estimated_energy_wh": energy_wh,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge deployment benchmark for the student keyword spotter.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/student_ce.pt")
    parser.add_argument("--model-kind", choices=["student", "torchscript"], default="student")
    parser.add_argument("--name", default=None)
    parser.add_argument("--baseline-checkpoint", default=None)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latency-runs", type=int, default=200)
    parser.add_argument("--warmup-runs", type=int, default=25)
    parser.add_argument("--throughput-runs", type=int, default=100)
    parser.add_argument("--throughput-batch-size", type=int, default=64)
    parser.add_argument("--battery-start", type=float, default=None)
    parser.add_argument("--battery-end", type=float, default=None)
    parser.add_argument("--power-watts", type=float, default=None)
    parser.add_argument("--out", default="outputs/logs/edge_benchmark.csv")
    args = parser.parse_args()

    dm = SpeechCommandsDataModule(
        batch_size=max(args.batch_size, args.throughput_batch_size),
        train_limit=100,
        val_limit=100,
        test_limit=args.test_limit,
    )
    dm.setup()
    loader = dm.test_dataloader()
    first_batch = next(iter(loader))
    latency_example = first_batch["logmel"][:1].cpu()
    throughput_batch = first_batch["logmel"][: args.throughput_batch_size].cpu()

    model, params, model_size_mb = load_model(args.checkpoint, args.model_kind)
    model.cpu().eval()
    predict = lambda x: model(x)

    rss_before = _peak_rss_mb()
    start_wall_total = time.perf_counter()
    accuracy = evaluate(model, loader, "cpu")
    latency = measure_latency_distribution_ms(predict, latency_example, args.warmup_runs, args.latency_runs)
    throughput = measure_throughput(predict, throughput_batch, args.warmup_runs, args.throughput_runs)
    total_wall_seconds = time.perf_counter() - start_wall_total
    rss_after = _peak_rss_mb()

    baseline_accuracy = None
    accuracy_drop = None
    if args.baseline_checkpoint:
        baseline, _, _ = load_model(args.baseline_checkpoint, "student")
        baseline_accuracy = evaluate(baseline.cpu().eval(), loader, "cpu")
        accuracy_drop = baseline_accuracy - accuracy

    row = {
        "name": args.name or Path(args.checkpoint).stem,
        "checkpoint": args.checkpoint,
        "model_kind": args.model_kind,
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "accuracy_drop_vs_baseline": accuracy_drop,
        "params": params,
        "model_size_mb": model_size_mb,
        "peak_rss_before_mb": rss_before,
        "peak_rss_after_mb": rss_after,
        "peak_rss_delta_mb": max(0.0, rss_after - rss_before),
        "test_limit": args.test_limit,
        "latency_batch_size": 1,
        "throughput_batch_size": throughput_batch.size(0),
        "total_benchmark_wall_seconds": total_wall_seconds,
    }
    row.update(latency)
    row.update(throughput)
    row.update(_battery_metrics(total_wall_seconds, args.battery_start, args.battery_end, args.power_watts))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    print(pd.DataFrame([row]).to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
