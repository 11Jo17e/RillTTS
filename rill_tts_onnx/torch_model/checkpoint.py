"""Build the Hanzi model and load EMA weights from a trusted checkpoint."""
from hashlib import sha256

import torch

from .dfot_audio import create_model
from .text_encoder import TextEncoder, VOCAB_PATH


def load_ema_checkpoint(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if state["vocab_sha256"] != sha256(VOCAB_PATH.read_bytes()).hexdigest():
        raise ValueError("Checkpoint does not match the bundled Hanzi vocabulary")
    return state


def make_text_encoder(config):
    model = config["model"]
    return TextEncoder(width=model["text_encoder_dim_for_gen"], max_length=model["text_seq_len"])


class FlowCheckpoint:
    def __init__(self, checkpoint, *, device="cpu"):
        state = load_ema_checkpoint(checkpoint)
        self.config = state["config"]
        self.distillation = state.get("distillation")
        self.model = create_model(self.config)
        self.model.load_state_dict(state["ema"], strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.text_encoder = make_text_encoder(self.config)
        self.text_encoder.load_state_dict(state["ema_text"], strict=True)
        self.text_encoder.to(device).eval().requires_grad_(False)
