import argparse
import time
import wave
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from src.data.speech_commands import CLASS_NAMES
from src.data.transforms import AudioViews
from src.models.student import StudentKWS


def load_wav(path: str) -> Tuple[torch.Tensor, int]:
    with wave.open(path, "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 1:
        audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(audio.copy()), sample_rate


def record_microphone(seconds: float, sample_rate: int) -> torch.Tensor:
    try:
        import sounddevice as sd
    except ImportError as error:
        raise RuntimeError("Install sounddevice for --mic mode: pip install sounddevice") from error

    samples = int(seconds * sample_rate)
    print(f"Recording {seconds:.1f}s... speak now")
    audio = sd.rec(samples, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return torch.from_numpy(audio[:, 0].copy())


def prepare_waveform(waveform: torch.Tensor, source_rate: int, sample_rate: int, clip_seconds: float) -> torch.Tensor:
    waveform = waveform.float()
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    target_samples = int(sample_rate * clip_seconds)
    if waveform.numel() < target_samples:
        waveform = F.pad(waveform, (0, target_samples - waveform.numel()))
    return waveform[:target_samples]


def load_model(path: str, model_kind: str) -> torch.nn.Module:
    if model_kind == "torchscript":
        return torch.jit.load(path, map_location="cpu").eval()

    checkpoint = torch.load(path, map_location="cpu")
    channels = int(checkpoint.get("student_channels", 24))
    model = StudentKWS(num_classes=len(CLASS_NAMES), channels=channels)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.no_grad()
def predict(model: torch.nn.Module, views: AudioViews, waveform: torch.Tensor, top_k: int) -> Tuple[str, float, list, float]:
    features = views(waveform)["logmel"].unsqueeze(0)
    start = time.perf_counter()
    logits = model(features)
    latency_ms = (time.perf_counter() - start) * 1000.0
    probs = logits.softmax(dim=-1).squeeze(0)
    values, indices = probs.topk(k=min(top_k, len(CLASS_NAMES)))
    top = [(CLASS_NAMES[int(idx)], float(value)) for value, idx in zip(values, indices)]
    label, confidence = top[0]
    return label, confidence, top, latency_ms


def print_prediction(label: str, confidence: float, top: list, latency_ms: float) -> None:
    top_text = ", ".join(f"{name}:{score:.2f}" for name, score in top)
    print(f"prediction={label} confidence={confidence:.3f} latency_ms={latency_ms:.2f} top={top_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live or WAV-file keyword spotting demo.")
    parser.add_argument("--model", default="outputs/checkpoints/student_ce_ch48_quantized.torchscript.pt")
    parser.add_argument("--model-kind", choices=["torchscript", "checkpoint"], default="torchscript")
    parser.add_argument("--wav", default=None)
    parser.add_argument("--mic", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--clip-seconds", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if not args.mic and not args.wav:
        raise SystemExit("Choose either --mic or --wav path/to/audio.wav")
    if not Path(args.model).exists():
        raise SystemExit(f"Model not found: {args.model}")

    model = load_model(args.model, args.model_kind)
    views = AudioViews(sample_rate=args.sample_rate)

    while True:
        if args.mic:
            waveform = record_microphone(args.clip_seconds, args.sample_rate)
            source_rate = args.sample_rate
        else:
            waveform, source_rate = load_wav(args.wav)
        waveform = prepare_waveform(waveform, source_rate, args.sample_rate, args.clip_seconds)
        result = predict(model, views, waveform, args.top_k)
        print_prediction(*result)

        if not args.loop:
            break


if __name__ == "__main__":
    main()
