from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import wave

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from datasets import Audio, Dataset, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader

from .transforms import AudioViews


CLASS_NAMES = ["yes", "no", "up", "down", "left", "right", "stop", "go", "unknown", "silence"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
KNOWN_COMMANDS = set(CLASS_NAMES[:-2])


def _label_name(features, label_id: int) -> str:
    return features["label"].int2str(int(label_id))


def _make_silence_dataset(count: int, sample_rate: int, split_name: str) -> Dataset:
    if count <= 0:
        count = 1
    rows = []
    for i in range(count):
        rows.append(
            {
                "audio": {"array": np.zeros(sample_rate, dtype=np.float32), "sampling_rate": sample_rate},
                "label": -1,
                "is_silence": True,
                "file": f"synthetic_silence_{split_name}_{i}.wav",
            }
        )
    return Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=sample_rate))


def _prepare_waveform(audio: Dict, sample_rate: int, num_samples: int) -> torch.Tensor:
    if isinstance(audio, str):
        waveform, sr = _load_wav_file(audio)
    elif isinstance(audio, dict) and "path" in audio and audio.get("path"):
        waveform, sr = _load_wav_file(audio["path"])
    else:
        if isinstance(audio, dict) and audio.get("array") is None and audio.get("path"):
            waveform, sr = _load_wav_file(audio["path"])
        else:
            waveform = torch.tensor(audio["array"], dtype=torch.float32)
            if waveform.dim() > 1:
                waveform = waveform.mean(dim=-1)
            sr = int(audio["sampling_rate"])
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    if waveform.numel() < num_samples:
        waveform = F.pad(waveform, (0, num_samples - waveform.numel()))
    return waveform[:num_samples]


def _load_wav_file(path: str) -> tuple:
    with wave.open(path, "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sample_width} bytes for {path}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(data.copy()), sample_rate


def _make_local_silence_rows(count: int, split_name: str) -> List[Dict]:
    if count <= 0:
        count = 1
    return [
        {
            "audio": "",
            "label": -1,
            "is_silence": True,
            "file": f"synthetic_silence_{split_name}_{i}.wav",
        }
        for i in range(count)
    ]


def _append_local_silence(split: Dataset, count: int, split_name: str) -> Dataset:
    rows = [split[i] for i in range(len(split))]
    rows.extend(_make_local_silence_rows(count, split_name))
    return Dataset.from_list(rows)


def _read_split_file(path: Path) -> set:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _load_local_speech_commands(data_dir: str) -> tuple:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Local Speech Commands dataset not found at {root}")

    label_names = sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and path.name != "_background_noise_"
    )
    label_to_id = {name: idx for idx, name in enumerate(label_names)}
    validation_files = _read_split_file(root / "validation_list.txt")
    testing_files = _read_split_file(root / "testing_list.txt")
    rows = {"train": [], "validation": [], "test": []}

    for label in label_names:
        for wav_path in sorted((root / label).glob("*.wav")):
            rel_path = f"{label}/{wav_path.name}"
            split = "validation" if rel_path in validation_files else "test" if rel_path in testing_files else "train"
            rows[split].append(
                {
                    "audio": str(wav_path),
                    "label": label_to_id[label],
                    "is_silence": False,
                    "file": rel_path,
                }
            )

    return (
        Dataset.from_list(rows["train"]),
        Dataset.from_list(rows["validation"]),
        Dataset.from_list(rows["test"]),
        label_names,
    )


def _load_hf_speech_commands(hf_name: str, hf_config: str, sample_rate: int) -> tuple:
    raw = load_dataset(hf_name, hf_config)
    label_names = raw["train"].features["label"].names
    train = raw["train"].cast_column("audio", Audio(sampling_rate=sample_rate))
    val = raw["validation"].cast_column("audio", Audio(sampling_rate=sample_rate))
    test = raw["test"].cast_column("audio", Audio(sampling_rate=sample_rate))
    return train, val, test, label_names


def _is_local_dataset_error(error: Exception) -> bool:
    message = str(error)
    return "Dataset scripts are no longer supported" in message or "Connection" in message or "not found" in message


class SpeechCommandsSubset(torch.utils.data.Dataset):
    def __init__(
        self,
        hf_dataset: Dataset,
        label_names: Optional[List[str]],
        sample_rate: int = 16000,
        clip_seconds: float = 1.0,
        feature_views: Optional[AudioViews] = None,
    ) -> None:
        self.dataset = hf_dataset
        self.label_names = label_names
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * clip_seconds)
        self.feature_views = feature_views or AudioViews(sample_rate=sample_rate)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.dataset[idx]
        if item.get("is_silence", False) or int(item["label"]) < 0:
            waveform = torch.zeros(self.num_samples, dtype=torch.float32)
            target_name = "silence"
        else:
            waveform = _prepare_waveform(item["audio"], self.sample_rate, self.num_samples)
            raw_name = self.label_names[int(item["label"])] if self.label_names else str(item["label"])
            target_name = raw_name if raw_name in KNOWN_COMMANDS else "unknown"
        views = self.feature_views(waveform)
        return {
            "waveform": waveform,
            "label": torch.tensor(CLASS_TO_ID[target_name], dtype=torch.long),
            "mfcc": views["mfcc"],
            "logmel": views["logmel"],
            "delta_mfcc": views["delta_mfcc"],
        }


def _balanced_filter(dataset: Dataset, label_names: List[str], limit: Optional[int], unknown_fraction: float) -> Dataset:
    if limit is None or limit <= 0 or len(dataset) <= limit:
        return dataset
    known_buckets = {name: [] for name in KNOWN_COMMANDS}
    unknown = []
    for i, label in enumerate(dataset["label"]):
        name = label_names[int(label)]
        if name in known_buckets:
            known_buckets[name].append(i)
        else:
            unknown.append(i)
    rng = np.random.default_rng(1337)
    selected = []
    unknown_count = int(limit * unknown_fraction)
    per_known = max(1, (limit - unknown_count) // len(known_buckets))
    for bucket in known_buckets.values():
        rng.shuffle(bucket)
        selected.extend(bucket[:per_known])
    rng.shuffle(unknown)
    selected.extend(unknown[:unknown_count])
    rng.shuffle(selected)
    return dataset.select(selected[:limit])


@dataclass
class SpeechCommandsDataModule:
    sample_rate: int = 16000
    clip_seconds: float = 1.0
    batch_size: int = 64
    num_workers: int = 2
    train_limit: int = 4000
    val_limit: int = 1000
    test_limit: int = 1000
    silence_fraction: float = 0.08
    unknown_fraction: float = 0.20
    hf_name: str = "google/speech_commands"
    hf_config: str = "v0.02"
    local_data_dir: str = "data/google_speech_commands"

    def setup(self) -> None:
        try:
            train, val, test, label_names = _load_hf_speech_commands(self.hf_name, self.hf_config, self.sample_rate)
            uses_local_files = False
        except Exception as error:
            if not _is_local_dataset_error(error):
                raise
            train, val, test, label_names = _load_local_speech_commands(self.local_data_dir)
            uses_local_files = True

        train = _balanced_filter(train, label_names, self.train_limit, self.unknown_fraction)
        val = _balanced_filter(val, label_names, self.val_limit, self.unknown_fraction)
        test = _balanced_filter(test, label_names, self.test_limit, self.unknown_fraction)

        for name, split in [("train", train), ("validation", val), ("test", test)]:
            n_silence = max(1, int(len(split) * self.silence_fraction))
            if uses_local_files:
                merged = _append_local_silence(split, n_silence, name)
            else:
                silence = _make_silence_dataset(n_silence, self.sample_rate, name)
                merged = concatenate_datasets([split, silence])
            setattr(self, f"{name}_dataset", SpeechCommandsSubset(merged, label_names, self.sample_rate, self.clip_seconds))

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.validation_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, shuffle=False)

    def _loader(self, dataset: torch.utils.data.Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers, pin_memory=True)
