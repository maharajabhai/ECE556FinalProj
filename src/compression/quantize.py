import argparse
from pathlib import Path

import torch

from src.data.speech_commands import CLASS_NAMES
from src.models.student import StudentKWS
from src.utils.model_size import model_profile


def dynamic_quantize_student(model: torch.nn.Module) -> torch.nn.Module:
    return torch.quantization.quantize_dynamic(model.cpu(), {torch.nn.Linear}, dtype=torch.qint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoints/student_ce.pt")
    parser.add_argument("--out", default="outputs/checkpoints/student_quantized.pt")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    channels = int(checkpoint.get("student_channels", 24))
    model = StudentKWS(num_classes=len(CLASS_NAMES), channels=channels)
    model.load_state_dict(checkpoint["model"])
    qmodel = dynamic_quantize_student(model)
    params, size_mb = model_profile(qmodel)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": qmodel.state_dict(),
            "classes": CLASS_NAMES,
            "student_channels": channels,
            "quantization": "dynamic_linear",
        },
        args.out,
    )
    scripted = torch.jit.script(qmodel)
    scripted.save(str(Path(args.out).with_suffix(".torchscript.pt")))
    print(f"saved {args.out} params={params} size_mb={size_mb:.3f}")


if __name__ == "__main__":
    main()
