"""Chunkwise PyTorch sampling with attention and convolution caches."""
from contextlib import contextmanager

import torch

from .low_level import CausalChannelLastConv1d
from .rotary_embeddings import compute_rope_rotations
from .transformer_layers import (
    HAS_FLEX_ATTENTION, attention, build_dense_chunk_mask,
    create_mask_with_padding_exclusion,
)


class CachedChunkFlow:
    def __init__(self, model, text, text_len, duration, attention_mode='dense'):
        if attention_mode not in ('dense', 'flex'):
            raise ValueError('attention_mode must be dense or flex')
        self.model = model
        self.attention_mode = attention_mode
        self.conditions = model.preprocess_conditions(text, text_len)
        self.text_len = text_len
        self.duration = duration
        self.prefix_len = 0
        self.conv_context = {}
        self.attn_context = {}
        self.mask_key = None
        self.joint_mask = None
        self.latent_mask = None
        self.convs = [m for m in model.modules() if isinstance(m, CausalChannelLastConv1d)]
        self.attns = [b.latent_block.attn for b in model.joint_blocks]
        self.text_attns = [b.text_block.attn for b in model.joint_blocks]
        self.attns += [b.attn for b in model.fused_blocks]

    @contextmanager
    def _capture(self):
        handles = []
        originals = {}
        captured = {}

        def conv_hook(module, inputs):
            width = module.total_padding
            if width:
                self.conv_context[module] = inputs[0][:, -width:].detach().clone()

        try:
            for conv in self.convs:
                handles.append(conv.register_forward_pre_hook(conv_hook))
            for attn in self.attns + self.text_attns:
                original = attn.pre_attention
                originals[attn] = original

                def wrapped(x, rot, *, _attn=attn, _original=original):
                    result = _original(x, rot)
                    captured[_attn] = (result[1].detach().clone(), result[2].detach().clone())
                    return result

                attn.pre_attention = wrapped
            yield captured
        finally:
            for handle in handles:
                handle.remove()
            for attn, original in originals.items():
                attn.pre_attention = original

    def refresh(self, prefix, ids, t=1.0):
        """Commit completed frames; t=1 matches the full-prefix sampler."""
        self.prefix_len = prefix.shape[1]
        times = torch.full(prefix.shape[:2], t, device=prefix.device, dtype=prefix.dtype)
        with self._capture() as captured:
            self.model.predict_flow(prefix, times, self.conditions, self.text_len,
                                    ids[:, :self.prefix_len], duration=self.duration)
        self.attn_context = captured

    def _rotations(self, start, end, device):
        if end <= self.model.latent_rot.shape[1]:
            return self.model.latent_rot[:, start:end].to(device=device)
        return compute_rope_rotations(end, self.model.hidden_dim // self.model.num_heads,
                                      10000, dtype=torch.float32, device=device)[:, start:end]

def chunk_ids_first(prefix_frames, end, chunk_size, first_chunk, device):
    positions = torch.arange(end, device=device)
    prefix_chunks = (prefix_frames + chunk_size - 1) // chunk_size
    reference_ids = positions // chunk_size + 1
    generated = positions - prefix_frames
    extra = torch.where(generated < first_chunk, 0, (generated - first_chunk) // chunk_size + 1)
    return torch.where(positions < prefix_frames, reference_ids, prefix_chunks + 1 + extra)[None]


@torch.inference_mode()
def stream_latents(model, reference, text, text_lengths, frames, *, steps, guided, seed=1234):
    """Yield only the newly generated latent frames for each chunk."""
    if reference.shape[0] != 1 or reference.shape[1] == 0 or frames < 1:
        raise ValueError("Expected one reference and a positive number of target frames")
    device = reference.device
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(1, frames, model.latent_dim, device=device, generator=generator)
    z = torch.cat((reference, noise), dim=1)
    prefix = reference.shape[1]
    branches = 3 if guided else 1
    if guided:
        text = torch.cat((text, torch.zeros_like(text), text))
        text_lengths = torch.cat((text_lengths, torch.ones_like(text_lengths), text_lengths))
    duration = torch.full((branches,), z.shape[1] / 25, device=device)
    from .fast_flow import FastFlow

    cache = FastFlow(model, text, text_lengths, duration)
    history = reference.expand(branches, -1, -1).clone()
    if guided:
        history[2].zero_()
    ids = chunk_ids_first(prefix, prefix, model.chunk_size, 8, device)
    cache.refresh(history, ids.expand(branches, -1))
    cache.prepare(z.shape[1], steps)
    start = prefix
    while start < z.shape[1]:
        end = min(start + (8 if start == prefix else model.chunk_size), z.shape[1])
        current = z[:, start:end].clone()
        for step in range(steps):
            velocity = cache.advance(current.expand(branches, -1, -1), step)
            if guided:
                both, no_text, no_reference = velocity.chunk(3)
                velocity = no_text + 5 * (both - no_text) + 2 * (both - no_reference)
            current = current + velocity / steps
        yield current
        if end < z.shape[1]:
            # Commit clean features only after the caller receives this block.
            cache.advance(current.expand(branches, -1, -1), steps)
        start = end
