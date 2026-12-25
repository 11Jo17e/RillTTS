"""Run CPU ONNX inference or verify a model bundle."""
import sys

from rill_tts_onnx.cli import main


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args if args[:1] in (["infer"], ["verify"]) else ["infer", *args])
