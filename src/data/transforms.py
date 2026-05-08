from typing import Dict

import torch
import torchaudio


class AudioViews(torch.nn.Module):
    """Create the three local observations used by the agents."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
    ) -> None:
        super().__init__()
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "hop_length": hop_length,
                "n_mels": n_mels,
                "center": True,
            },
        )
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
            center=True,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power")
        self.delta = torchaudio.transforms.ComputeDeltas()

    def forward(self, waveform: torch.Tensor) -> Dict[str, torch.Tensor]:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mfcc = self.mfcc(waveform)
        logmel = self.db(self.melspec(waveform))
        delta_mfcc = self.delta(mfcc)
        return {
            "mfcc": self._norm(mfcc),
            "logmel": self._norm(logmel),
            "delta_mfcc": self._norm(delta_mfcc),
        }

    @staticmethod
    def _norm(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        return (x - mean) / std

