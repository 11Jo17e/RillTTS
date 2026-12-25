"""Command line entry point for local Hanzi model bundles."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from .bundle import read_bundle


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rill-tts")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Verify a model bundle's SHA-256 checksums")
    verify.add_argument("--model", required=True, type=Path)
    run = commands.add_parser("infer", help="Synthesize from a voice reference and target text")
    run.add_argument("--model", required=True, type=Path)
    run.add_argument("--reference-audio", required=True, type=Path)
    run.add_argument("--reference-text", required=True)
    run.add_argument("--text", required=True)
    run.add_argument("--output", required=True, help="WAV path or '-' for raw mono s16le stdout")
    run.add_argument("--seconds", type=float)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            config = read_bundle(args.model, verify=True)
            print(f"Verified {config['preset']} ({config['checkpoint']})")
        else:
            infer(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"rill-tts: {error}\n")


def infer(args):
    from .runtime import RillTTS

    output = None if args.output == "-" else Path(args.output)
    if output is not None and output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    model = RillTTS(args.model, threads=args.threads)
    chunks = model.stream(
        args.reference_audio, args.reference_text, args.text, seconds=args.seconds, seed=args.seed,
    )
    write_stream(chunks, args.output, model.sample_rate, model.config["preset"])


def write_stream(chunks, destination, sample_rate, preset):
    import numpy as np
    import soundfile as sf

    output = None if destination == "-" else Path(destination)
    if output is not None and output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    start = perf_counter()
    first = None
    samples = 0
    count = 0

    def write_chunks(write):
        nonlocal first, samples, count
        for pcm in chunks:
            if first is None:
                first = perf_counter()
            if not np.isfinite(pcm).all():
                raise ValueError("Decoder produced non-finite audio")
            write(pcm)
            samples += pcm.size
            count += 1

    if output is None:
        def write_pcm(pcm):
            s16 = np.round(np.clip(pcm, -1.0, 32767 / 32768) * 32768).astype("<i2")
            sys.stdout.buffer.write(s16.tobytes())
            sys.stdout.buffer.flush()

        write_chunks(write_pcm)
    else:
        with NamedTemporaryFile(dir=output.parent, prefix=".rill-tts-", suffix=".wav") as temp:
            with sf.SoundFile(temp, mode="w", samplerate=sample_rate, channels=1,
                              subtype="PCM_16", format="WAV") as wav:
                write_chunks(wav.write)
            os.link(temp.name, output)

    audio_seconds = samples / sample_rate
    elapsed = perf_counter() - start
    print(json.dumps({
        "preset": preset, "audio_seconds": audio_seconds, "chunks": count,
        "ttfa_seconds": first - start, "rtf": elapsed / audio_seconds,
    }), file=sys.stderr)


if __name__ == "__main__":
    main()
