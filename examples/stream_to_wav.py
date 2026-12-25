"""Consume PCM blocks from the Python API and save them to a WAV."""
import argparse
from time import perf_counter

import soundfile as sf

from rill_tts_onnx.runtime import RillTTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference-audio", required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    model = RillTTS(args.model, threads=args.threads)
    chunks = model.stream(args.reference_audio, args.reference_text, args.text, seconds=args.seconds)
    with open(args.output, "xb") as file, sf.SoundFile(
        file, mode="w", samplerate=model.sample_rate, channels=1, subtype="PCM_16", format="WAV"
    ) as output:
        start = perf_counter()
        for index, pcm in enumerate(chunks, 1):
            print(f"Block {index}: {len(pcm)} samples at {perf_counter() - start:.3f}s")
            output.write(pcm)


if __name__ == "__main__":
    main()
