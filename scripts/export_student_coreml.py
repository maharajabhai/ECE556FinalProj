import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.student import StudentKWS

CLASS_NAMES = ["yes", "no", "up", "down", "left", "right", "stop", "go", "unknown", "silence"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the student KWS CNN to Core ML.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/student_ce_ch48.pt")
    parser.add_argument("--out", default="outputs/checkpoints/StudentKWS.mlpackage")
    parser.add_argument("--ios-target", default="15")
    args = parser.parse_args()

    try:
        import coremltools as ct
    except ImportError as error:
        raise SystemExit("Install coremltools first: pip install coremltools") from error

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    channels = int(checkpoint.get("student_channels", 24))
    model = StudentKWS(num_classes=len(CLASS_NAMES), channels=channels)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    example = torch.randn(1, 1, 64, 101)
    traced = torch.jit.trace(model, example)

    minimum_deployment_target = getattr(ct.target, f"iOS{args.ios_target}")
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=minimum_deployment_target,
        inputs=[ct.TensorType(name="logmel", shape=example.shape)],
        outputs=[ct.TensorType(name="logits")],
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))

    metadata = {
        "classes": CLASS_NAMES,
        "input": "1 x 1 x 64 x 101 normalized log-mel spectrogram",
        "sample_rate": 16000,
        "clip_seconds": 1.0,
        "n_fft": 400,
        "hop_length": 160,
        "n_mels": 64,
        "preprocessing": "power mel spectrogram -> amplitude_to_db(stype='power') -> per-clip mean/std normalization",
    }
    out_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out_path}")
    print(f"saved {out_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()
