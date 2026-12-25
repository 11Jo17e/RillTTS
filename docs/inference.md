# Inference and streaming

Use a clear reference recording and provide its exact transcript. Pass the text
you want spoken as the target. The model accepts up to 640 tokens across both
transcripts. The reference and generated audio share a 30.72-second context.
Pass `--seconds` to set the target duration. Otherwise the runtime estimates it
from the reference transcript.

## Verify a model bundle

```bash
python infer_onnx.py verify --model ./models/rilltts
```

Keep the files in each [ONNX bundle](model-bundle.md) together. A full-precision
bundle occupies about 2.7 GiB.

## Stream audio

Use `--output -` to write raw 24 kHz mono signed 16-bit little-endian PCM to
standard output. The Python API yields mono float32 arrays at the same sample
rate.

```python
from rill_tts_onnx.runtime import RillTTS

model = RillTTS("./models/rilltts", threads=4)
for pcm in model.stream(
    "reference.wav",
    "This is what I said in the clip.",
    "Shall we meet tomorrow morning?",
):
    print(pcm.shape)
```

Reuse the model instance across requests to keep the ONNX sessions loaded.
The [runnable Python example](../examples/stream_to_wav.py) writes segments to
WAV and records when each one arrives. The first complete block is 320 ms of
audio. Later complete blocks are 1.28 s. The final block ends at the requested
duration. These values describe audio block lengths. Measured response times
depend on the model and hardware. See the [CPU benchmark](benchmark.md).

## PyTorch inference

The PyTorch entry point runs the text encoder and generator with the matching
ONNX audio codec. Use a trusted PyTorch checkpoint and its matching codec.
Add `--device cuda` to run the PyTorch model on a GPU.

```bash
python -m pip install ".[training]"
python infer_torch.py --checkpoint ./checkpoints/rilltts.pt \
  --codec-dir ./models/rilltts --reference-audio ./reference.wav \
  --reference-text "This is what I said in the clip." \
  --text "Shall we meet tomorrow morning?" --output generated.wav
```

## Export to ONNX

Install the export tools. Provide a trusted PyTorch checkpoint and the matching
codec directory. The output directory must be new and its parent must exist.

```bash
python -m pip install ".[training,export]"
bash export_onnx.sh ./checkpoints/rilltts.pt ./models/codec ./models/rilltts base8
bash export_onnx.sh ./checkpoints/rilltts-4step.pt ./models/codec ./models/rilltts-4step dmd4
```

See [export validation](onnx-validation.md) to compare the resulting audio
with PyTorch.
