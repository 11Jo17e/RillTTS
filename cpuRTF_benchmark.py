"""Measure single-stream CPU RTF and TTFA on a fixed request manifest."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np


def read_requests(path):
    requests = []
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                utt, wav, ref, text = (row[key] for key in ("utt", "wav", "ref", "text"))
                seconds = float(row["seconds"])
                if not all(isinstance(value, str) and value.strip()
                           for value in (utt, wav, ref, text)):
                    raise ValueError("utt, wav, ref and text must be nonempty strings")
                if not math.isfinite(seconds) or seconds <= 0 or utt in ids:
                    raise ValueError("expected a unique utt and positive finite seconds")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            ids.add(utt)
            requests.append({
                "utt": utt, "wav": path.parent / wav, "ref": ref, "text": text,
                "seconds": seconds,
            })
    if not requests:
        raise ValueError("Manifest contains no requests")
    return requests


def measure(model, request, seed):
    start = perf_counter()
    blocks = iter(model.stream(
        request["wav"], request["ref"], request["text"],
        seconds=request["seconds"], seed=seed,
    ))
    first = next(blocks, None)
    ttfa = perf_counter() - start
    if first is None or first.size == 0:
        raise RuntimeError(f"No audio for {request['utt']}")
    samples = first.size + sum(block.size for block in blocks)
    elapsed = perf_counter() - start
    if samples != round(request["seconds"] * model.sample_rate):
        raise RuntimeError(f"Unexpected PCM length for {request['utt']}: {samples}")
    return {
        "utt": request["utt"], "ttfa_seconds": ttfa, "wall_seconds": elapsed,
        "audio_seconds": samples / model.sample_rate,
    }


def summarize(rows):
    ttfa = [row["ttfa_seconds"] for row in rows]
    audio = sum(row["audio_seconds"] for row in rows)
    wall = sum(row["wall_seconds"] for row in rows)
    return {
        "requests": len(rows), "audio_seconds": audio, "wall_seconds": wall,
        "rtf": wall / audio,
        "ttfa_p50_ms": float(np.percentile(ttfa, 50) * 1000),
        "ttfa_p95_ms": float(np.percentile(ttfa, 95) * 1000),
    }


def main():
    from rill_tts_onnx.runtime import RillTTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True,
                        help="ONNX bundle directory, also used for RedAE in PyTorch mode")
    parser.add_argument("--checkpoint", type=Path,
                        help="Run the PyTorch generator with the bundle's RedAE graphs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1 or args.warmup < 0 or args.seed < 0:
        parser.error("threads and repeats must be positive, warmup and seed nonnegative")

    requests = read_requests(args.manifest)
    if args.checkpoint:
        from rill_tts_onnx.torch_model.inference import TorchTTS

        model = TorchTTS(args.checkpoint, args.model, threads=args.threads)
        backend = "pytorch-generator-onnx-redae"
        settings = {"steps": model.steps, "guided": model.guided}
    else:
        model = RillTTS(args.model, threads=args.threads)
        backend = "onnx"
        settings = {
            key: model.config[key]
            for key in ("steps", "branches", "first_chunk", "later_chunk")
            if key in model.config
        }
    for index in range(args.warmup):
        measure(model, requests[index % len(requests)], args.seed)

    rows = [
        dict(measure(model, request, args.seed), repeat=repeat)
        for repeat in range(1, args.repeats + 1)
        for request in requests
    ]
    report = {
        "backend": backend, "bundle": str(args.model), "checkpoint": str(args.checkpoint)
        if args.checkpoint else None,
        "manifest": str(args.manifest), "threads": args.threads,
        "warmup": args.warmup, "repeats": args.repeats, "seed": args.seed,
        "sample_rate": model.sample_rate, "settings": settings,
        "summary": summarize(rows), "per_request": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
