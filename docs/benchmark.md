# CPU efficiency benchmark

Run from the repository root. Use the same ordered request manifest, CPU
affinity, thread count, warm-up count and seed for each preset. Run one
benchmark process at a time. Record the CPU model, software versions and
affinity alongside the JSON results.

```bash
python -m pip install .
taskset -c 16-19 python cpuRTF_benchmark.py --model ./models/rilltts \
  --manifest ./examples/benchmark_manifest.jsonl --threads 4 --warmup 5 \
  --output base8.json
taskset -c 16-19 python cpuRTF_benchmark.py --model ./models/rilltts-4step \
  --manifest ./examples/benchmark_manifest.jsonl --threads 4 --warmup 5 \
  --output dmd4.json
```

Replace the example audio paths and transcripts with matching recordings.
Switch the CPU list to available cores on your machine. `taskset` is optional
and Linux-specific. For the release PyTorch path, install `.[training]` and
add `--checkpoint` pointing to the matching PyTorch checkpoint. This runs the
PyTorch text encoder and generator with the bundle's ONNX RedAE codec. The
benchmark JSON labels this backend separately.

Each JSONL row supplies a unique `utt`, the `wav` path (absolute or relative
to the manifest), its transcript `ref`, the target `text`, and target
duration `seconds`. Explicit durations keep the generated sample counts
comparable. `--repeats` can replay the complete manifest in the same order.

- TTFA starts immediately before invoking the streaming API and stops when
  the first decoded PCM block is available. The report gives P50 and P95
  across requests and repetitions.
- RTF divides the sum of full request wall times by the sum of emitted
  audio durations. A smaller value indicates faster synthesis.
- Both timings include reading the reference WAV, preprocessing, text and
  codec inference. Model loading, warm-up, WAV output and playback are excluded.

The example manifest illustrates the input format. Use the exact request
set, backend and hardware from a reported experiment to reproduce its numbers.
