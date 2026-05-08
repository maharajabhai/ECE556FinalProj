# iPhone Keyword Spotting Demo

The shortest real on-device demo path is Core ML:

1. Export the float student checkpoint to `StudentKWS.mlpackage`.
2. Add that model package to a small Xcode iOS app.
3. Record one second of microphone audio at 16 kHz.
4. Compute the same log-mel feature tensor used during training.
5. Run Core ML and display the top class.

The existing Python demo already shows the contract:

- Classes: `yes`, `no`, `up`, `down`, `left`, `right`, `stop`, `go`, `unknown`, `silence`
- Input audio: one second, mono, 16 kHz
- Model input: normalized log-mel tensor with shape `1 x 1 x 64 x 101`
- Feature constants: `n_fft=400`, `hop_length=160`, `n_mels=64`, `center=True`

## Export Core ML

Use the non-quantized checkpoint for Core ML conversion. The existing dynamically quantized TorchScript file is useful for CPU PyTorch demos, but Core ML conversion is much happier with the float model.

```bash
cd /home/bluitel/ECE556FinalProj/project
conda activate marl-audio
pip install -r requirements.txt
pip install coremltools
python scripts/export_student_coreml.py \
  --checkpoint outputs/checkpoints/student_ce_ch48.pt \
  --out outputs/checkpoints/StudentKWS.mlpackage
```

This also writes `outputs/checkpoints/StudentKWS.json` with the class labels and preprocessing constants.

## Xcode App Shape

Create a plain SwiftUI iOS app and drag `StudentKWS.mlpackage` into the project. The app only needs three pieces:

- `AVAudioEngine` or `AVAudioRecorder` to capture one-second clips.
- Accelerate/vDSP code to compute the power mel spectrogram, dB scaling, and per-clip normalization.
- A Core ML call that feeds an `MLMultiArray` named `logmel` and reads the `logits` output.

After inference, apply softmax to the ten logits and show the highest class and confidence.

## Demo Shortcut

For a final video, use a large label and confidence readout with a single record button. Say one keyword per recording window, wait for the label to update, then repeat. Use the known commands above; unrelated words should usually map to `unknown`.

## Faster Backup Demo

If the native iOS preprocessing takes too long to finish, the repo already has a working microphone demo on a laptop:

```bash
cd /home/bluitel/ECE556FinalProj/project
python -m src.demo_keyword --mic --loop
```

That is not phone deployment, but it is a useful fallback for validating the model behavior before wiring the Swift preprocessing.
