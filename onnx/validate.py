"""Compare exported ONNX audio with CPU PyTorch audio using the same noise."""
import argparse
import json
import math

import numpy as np


def compare(expected, actual, samples, max_rmse):
    expected = list(expected)
    actual = list(actual)
    shapes = [block.shape for block in expected]
    if not shapes or shapes != [block.shape for block in actual]:
        raise ValueError("PCM block shapes differ or no audio was produced")
    if any(len(shape) != 1 or shape[0] == 0 for shape in shapes):
        raise ValueError("Expected nonempty mono PCM blocks")
    expected = np.concatenate(expected).astype(np.float64)
    actual = np.concatenate(actual).astype(np.float64)
    if expected.size != samples or not (np.isfinite(expected).all() and np.isfinite(actual).all()):
        raise ValueError("PCM has an unexpected sample count or contains nonfinite values")
    error = actual - expected
    rmse = float(np.sqrt(np.mean(error ** 2)))
    return {
        "samples": samples, "blocks": [shape[0] for shape in shapes],
        "pcm_rmse": rmse, "pcm_max_abs_error": float(np.max(np.abs(error))),
        "max_pcm_rmse": max_rmse, "passed": rmse <= max_rmse,
    }


def main():
    import torch

    from rill_tts_onnx.runtime import RillTTS
    from rill_tts_onnx.torch_model.inference import TorchTTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-audio", required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-pcm-rmse", type=float, default=0.001)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds, args.max_pcm_rmse)):
        parser.error("seconds and max-pcm-rmse must be positive and finite")

    exported = RillTTS(args.model, threads=args.threads)
    config = exported.config
    baseline = TorchTTS(args.checkpoint, args.model, threads=args.threads, steps=config["steps"])
    if baseline.guided != (config["branches"] == 3):
        parser.error("checkpoint guidance does not match the ONNX bundle")
    samples = round(args.seconds * exported.sample_rate)
    hop = config["hop_length"]
    frames = (samples + hop - 1) // hop
    if not 1 <= frames <= config["max_context_frames"]:
        parser.error("target duration is outside the bundle frame budget")
    noise = torch.randn(
        (1, frames, config["latent_dim"]),
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
    ).numpy()
    prompt = (args.reference_audio, args.reference_text, args.text)
    report = compare(
        baseline.stream(*prompt, seconds=args.seconds, seed=args.seed),
        exported.stream(*prompt, seconds=args.seconds, noise=noise),
        samples, args.max_pcm_rmse,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
