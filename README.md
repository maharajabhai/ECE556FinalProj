# MARL-Guided Multi-Exit Multi-Teacher Distillation for On-Device Audio Keyword Spotting

This repository is a PyTorch research prototype for studying whether a cooperative multi-agent keyword spotting system can provide stronger teacher signals for a compact on-device student model. The intended deployment target is Raspberry Pi 5-style CPU inference, so the code uses small CNN/DS-CNN style models, CPU latency proxies, PyTorch checkpoints, TorchScript export, and PyTorch-only compression.

## Research Idea

The prototype has two connected parts:

1. A simplified Dec-POMDP-inspired multi-agent audio inference system.
2. A multi-exit multi-teacher distillation pipeline that compresses the system into one small student.

Each agent observes a different feature view of the same one-second audio clip:

- Agent 1: MFCC
- Agent 2: log-mel spectrogram
- Agent 3: delta-MFCC

Each agent has three early exits. With three agents and three exits, every sample produces nine teacher outputs. The main research question is whether aggregating these agent-exit teachers by confidence, entropy, or MARL policy selection improves student accuracy and compression robustness compared with single-teacher or final-ensemble distillation.

## Dec-POMDP / MARL Framing

Agents are local audio feature models. Each local observation can include the feature representation, exit depth, logits, confidence, entropy, and top probabilities. The action space is:

- `EXIT_NOW`: stop and use the current prediction.
- `CONTINUE`: evaluate a deeper exit.
- `DEFER`: defer to multi-agent consensus.

The shared reward is:

```text
reward = accuracy_reward - alpha * latency_cost - beta * compute_cost
```

The first implementation includes a confidence/defer heuristic and a small optional REINFORCE policy network. The heuristic is intentionally simple so experiments can focus on whether early exits and teacher aggregation help.

## Dataset

The data pipeline uses Hugging Face `datasets.load_dataset()` with Google Speech Commands:

- `yes`
- `no`
- `up`
- `down`
- `left`
- `right`
- `stop`
- `go`
- `unknown`
- `silence`

Unselected spoken commands map to `unknown`. Silence examples are synthesized as zero waveforms. Audio is resampled to 16 kHz and padded/truncated to one second.

## Setup

```bash
cd project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run scripts as modules from the `project/` directory so imports resolve cleanly.

## Train Agents

```bash
python -m src.training.train_agents \
  --epochs 5 \
  --train-limit 4000 \
  --val-limit 1000 \
  --out outputs/checkpoints/agents.pt
```

The default limits are deliberately small for laptop iteration. Increase them for stronger results.

Optional same-agent self-distillation trains the final exit as a teacher for earlier exits while keeping the rest of the pipeline unchanged:

```bash
python -m src.training.train_agents \
  --epochs 5 \
  --train-limit 4000 \
  --val-limit 1000 \
  --self-distill-lambda 0.5 \
  --self-distill-temperature 3.0 \
  --out outputs/checkpoints/agents_self_distill.pt
```

## Evaluate Agents and Cache Teachers

Validation teacher cache:

```bash
python -m src.evaluation.evaluate_agents \
  --checkpoint outputs/checkpoints/agents.pt \
  --split val \
  --cache-teachers \
  --cache-out outputs/checkpoints/val_teachers.pt
```

Training teacher cache:

```bash
python -m src.evaluation.evaluate_agents \
  --checkpoint outputs/checkpoints/agents.pt \
  --split train \
  --cache-teachers \
  --cache-out outputs/checkpoints/train_teachers.pt
```

This produces CSV logs and figures for agent/exit accuracy, confidence calibration, and policy accuracy-vs-latency proxy.

## Train Students

Cross-entropy baseline:

```bash
python -m src.training.train_student_ce \
  --epochs 5 \
  --out outputs/checkpoints/student_ce.pt
```

Knowledge distillation variants:

```bash
python -m src.training.train_student_kd --method single_best
python -m src.training.train_student_kd --method uniform
python -m src.training.train_student_kd --method final_exit
python -m src.training.train_student_kd --method confidence_weighted
python -m src.training.train_student_kd --method entropy_weighted
python -m src.training.train_student_kd --method topk_confidence
```

The KD loss is:

```text
CE(student_logits, true_label)
+ lambda_kd * KL(student_log_probs / T, teacher_probs / T) * T^2
```

## Optional Learned Policy

```bash
python -m src.training.train_policy \
  --agents outputs/checkpoints/agents.pt \
  --out outputs/checkpoints/policy.pt
```

This is a minimal REINFORCE demonstration, not a full RL benchmark.

## Evaluate Students

```bash
python -m src.evaluation.evaluate_student \
  --checkpoints \
    outputs/checkpoints/student_ce.pt \
    outputs/checkpoints/student_kd_single_best.pt \
    outputs/checkpoints/student_kd_uniform.pt \
    outputs/checkpoints/student_kd_final_exit.pt \
    outputs/checkpoints/student_kd_confidence_weighted.pt \
  --names ce single uniform final confidence
```

Outputs include accuracy, parameter count, checkpoint size, and CPU proxy latency.

## Compression

Dynamic quantization of linear layers:

```bash
python -m src.compression.quantize \
  --checkpoint outputs/checkpoints/student_ce.pt \
  --out outputs/checkpoints/student_quantized.pt
```

Unstructured pruning:

```bash
python -m src.compression.prune \
  --checkpoint outputs/checkpoints/student_ce.pt \
  --amount 0.25 \
  --out outputs/checkpoints/student_pruned.pt
```

Compression evaluation:

```bash
python -m src.evaluation.evaluate_compression
```

This is CPU proxy evaluation unless run directly on a Raspberry Pi 5.

## Edge Benchmark Metrics

After training or exporting a student model, run the deployment benchmark to collect the performance metrics needed for the edge-device report:

```bash
python -m src.evaluation.benchmark_edge \
  --checkpoint outputs/checkpoints/student_kd_confidence_weighted.pt \
  --model-kind student \
  --name student_kd_confidence \
  --baseline-checkpoint outputs/checkpoints/student_ce.pt \
  --test-limit 1000 \
  --out outputs/logs/edge_benchmark.csv
```

For a TorchScript/quantized model:

```bash
python -m src.evaluation.benchmark_edge \
  --checkpoint outputs/checkpoints/student_quantized.torchscript.pt \
  --model-kind torchscript \
  --name student_quantized \
  --baseline-checkpoint outputs/checkpoints/student_ce.pt \
  --test-limit 1000 \
  --out outputs/logs/edge_benchmark.csv
```

The benchmark logs latency mean/median/p95/p99, throughput in samples/sec, process CPU efficiency, peak resident memory, model size, accuracy, and accuracy degradation versus the baseline checkpoint. Battery impact can be recorded manually by passing `--battery-start` and `--battery-end`, or estimated from an external power measurement with `--power-watts`.

## Implementation and Performance Metrics Coverage

This section maps the final implementation to the project rubric categories.

### Implementation

#### Model Architecture Design

The deployed student model is `StudentKWS`, a compact CNN in `src/models/student.py` designed for CPU-only keyword spotting. It uses a small configurable channel count, depthwise separable convolution blocks from `src/models/early_exit.py`, two stride-2 downsampling stages, global average pooling, and one linear classifier. This keeps the parameter count and activation memory small enough for Raspberry Pi 5-style devices and mobile CPU inference.

The teacher system is larger but remains efficient: three early-exit CNN agents process MFCC, log-mel, and delta-MFCC views, and each agent can stop at shallow exits when confidence is high. The student distills those nine agent-exit outputs into one deployable log-mel model, avoiding the cost of running the full multi-agent system on device.

Memory optimization is handled through:

- A one-second fixed input window with a normalized `1 x 1 x 64 x 101` log-mel tensor.
- Depthwise separable convolution blocks to reduce multiply-adds and weights.
- Adaptive average pooling before classification instead of large dense layers.
- CPU evaluation and export paths that keep inference batch sizes explicit.
- Checkpoint/model-size reporting through `src/utils/model_size.py` and the evaluation scripts.

#### Model Optimization

The repository includes three compression paths:

- Quantization: `src/compression/quantize.py` applies PyTorch dynamic int8 quantization to linear layers, writes a quantized checkpoint, and exports a TorchScript file for CPU deployment.
- Pruning: `src/compression/prune.py` applies L1 unstructured pruning to convolution and linear weights, then removes the pruning reparameterization so the saved checkpoint is directly loadable.
- Distillation-based compression: `src/training/train_student_kd.py` trains the compact student from multi-agent teacher outputs using single-teacher, uniform, final-exit, confidence-weighted, entropy-weighted, and top-k confidence aggregation strategies.

Compression can be evaluated with:

```bash
python -m src.evaluation.evaluate_compression
```

For the current 48-channel student, the project includes compressed artifacts such as:

- `outputs/checkpoints/student_ce_ch48_quantized.pt`
- `outputs/checkpoints/student_ce_ch48_quantized.torchscript.pt`
- `outputs/checkpoints/StudentKWS.mlpackage`

#### Device Integration

The primary target device is an iPhone 17. The PyTorch and TorchScript paths are intended for that target, with all benchmarks runnable on CPU. The README commands above show how to benchmark both regular student checkpoints and TorchScript quantized checkpoints.

The repository also includes an iPhone/Core ML demo path:

- `scripts/export_student_coreml.py` exports the trained student to `outputs/checkpoints/StudentKWS.mlpackage`.
- `outputs/checkpoints/StudentKWS.json` records class labels and preprocessing constants.
- `docs/iphone_demo.md` documents the iOS app shape, microphone input contract, log-mel preprocessing requirements, and Core ML invocation.

Hardware-specific optimization work includes CPU-only inference, TorchScript export for PyTorch edge runtimes, Core ML export for Apple devices, fixed-size audio preprocessing, and small batch-size benchmark modes. Basic error handling is implemented in the export and benchmark tools through explicit argument validation, missing dependency messages, filesystem directory creation, checkpoint loading checks, and optional battery/power inputs.

### Performance Metrics

#### Inference Speed

`src/evaluation/benchmark_edge.py` measures single-sample latency after warmup and reports:

- Mean latency.
- Median latency.
- p95 latency.
- p99 latency.
- Minimum and maximum latency.

The same script measures throughput with configurable batch size and reports samples per second, benchmark wall time, and process CPU time. Run it on the target device for final hardware numbers:

```bash
python -m src.evaluation.benchmark_edge \
  --checkpoint outputs/checkpoints/student_ce_ch48_quantized.torchscript.pt \
  --model-kind torchscript \
  --name student_ce_ch48_quantized \
  --baseline-checkpoint outputs/checkpoints/student_ce_ch48.pt \
  --test-limit 1000 \
  --out outputs/logs/edge_benchmark.csv
```

#### Resource Utilization

The edge benchmark records peak resident memory before and after evaluation, model size in MB, visible CPU cores, process CPU seconds, and CPU efficiency as both a fraction and percentage. These metrics are written to `outputs/logs/edge_benchmark.csv`.

Battery impact can be captured in two ways:

- Pass `--battery-start` and `--battery-end` to log battery percentage drop during the benchmark.
- Pass `--power-watts` to estimate energy in watt-hours from wall-clock runtime and external power measurement.

GPU efficiency is not a primary target for this project because the intended deployment is CPU-only edge inference. If a GPU-enabled machine is used for development, those numbers should be labeled separately from Raspberry Pi or phone deployment results.

#### Accuracy Metrics

Student accuracy is evaluated with `src/evaluation/evaluate_student.py`, while compression and deployment comparisons can be captured with `src/evaluation/evaluate_compression.py` and `src/evaluation/benchmark_edge.py`.

The benchmark supports baseline comparison through `--baseline-checkpoint` and writes:

- Current model accuracy.
- Baseline model accuracy.
- Accuracy drop versus baseline.
- Model size and parameter count when available.

These fields make it possible to report model accuracy comparison and performance degradation after quantization, pruning, distillation, TorchScript export, or Core ML export. Initial model accuracy is tracked for analysis, but the final emphasis is the post-optimization accuracy/latency/resource tradeoff.

## Figures

The evaluation scripts generate:

- `outputs/figures/accuracy_vs_exit_depth.png`
- `outputs/figures/confidence_vs_correctness.png`
- `outputs/figures/policy_accuracy_vs_latency.png`
- `outputs/figures/aggregation_vs_student_accuracy.png`
- `outputs/figures/student_accuracy_vs_model_size.png`
- `outputs/figures/original_vs_compressed_latency.png`

## Expected Hardware

The prototype is designed to run on a laptop CPU/GPU for development and report CPU timing as an edge proxy. For the final on-device claim, rerun `evaluate_student.py` and `evaluate_compression.py` on an iPhone simulator board and label those results separately from laptop proxy numbers.

## Code Map

- `src/data/`: Speech Commands loading, class mapping, silence synthesis, audio feature views.
- `src/models/`: multi-agent early-exit CNNs, student CNN, policy network.
- `src/training/`: agent, student CE, student KD, and optional policy training.
- `src/distillation/`: teacher caching, aggregation, and KD loss.
- `src/compression/`: PyTorch dynamic quantization and pruning.
- `src/evaluation/`: metrics, latency proxy, experiment scripts, plots.
