"""Data and model helpers shared by trajectory warm-start and DMD."""
from torch.utils.data import DataLoader
import torch

from .data import ShardBatchSampler, TranscriptDataset, collate_latents
from ..torch_model.dfot_audio import create_model
from ..torch_model.checkpoint import load_ema_checkpoint, make_text_encoder


def add_common_arguments(parser):
    from pathlib import Path

    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--latent-stats", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")


def teacher_and_encoder(path, device):
    state = load_ema_checkpoint(path)
    config = state["config"]
    teacher = create_model(config).to(device).eval().requires_grad_(False)
    teacher.load_state_dict(state["ema"])
    encoder = make_text_encoder(config).to(device).eval().requires_grad_(False)
    encoder.load_state_dict(state["ema_text"])
    return state, teacher, encoder


def training_batches(args, model_config, device, *, seed, start=0, fixed_batch=False):
    dataset = TranscriptDataset(args.manifest, args.latent_stats)
    if dataset.frame_lengths is None:
        raise ValueError("Run prepare_data.py index to create the frame index")
    if args.steps < 1 or args.workers < 0 or args.batch_size < 1:
        raise ValueError("Steps and batch size must be positive and workers must be nonnegative")
    def sampler(epoch, batch_offset=0):
        return ShardBatchSampler(
            dataset.shard_ids, 0, 1, args.batch_size, seed, epoch, batch_offset,
            frame_lengths=dataset.frame_lengths, bucket_width=dataset.metadata["frame_bucket_width"],
            text_tokens=model_config["text_seq_len"],
            min_batch_size=args.batch_size if fixed_batch else min(8, args.batch_size),
            frame_budget=args.batch_size * model_config["latent_seq_len"],
        )
    batches = len(sampler(0))
    if not batches:
        raise ValueError("The manifest has no complete batches for this batch size")
    epoch, offset = divmod(start, batches)
    while True:
        worker_rng = torch.Generator().manual_seed(seed) if fixed_batch else None
        yield from DataLoader(dataset, batch_sampler=sampler(epoch, offset), collate_fn=collate_latents,
                              num_workers=args.workers, pin_memory=device.type == "cuda", generator=worker_rng)
        epoch += 1
        offset = 0


def batch_context(batch, size, device):
    refs, starts, ends = [], [], []
    for length in batch['lengths'].tolist():
        if length < 2:
            raise ValueError('Need reference and target frames')
        cap = max(1, length - 8)
        lo, hi = min(75, cap), min(125, cap)
        if cap >= 126 and torch.rand(()).item() < 1 / 3:
            lo, hi = 126, min(175, cap)
        ref = torch.randint(lo, hi + 1, ()).item()
        later = max(0, (length - ref - 8 + size - 1) // size)
        block = 0 if torch.rand(()).item() < .25 else torch.randint(later + 1, ()).item()
        start = ref if block == 0 else ref + 8 + (block - 1) * size
        refs.append(ref)
        starts.append(start)
        ends.append(min(start + (8 if block == 0 else size), length))
    ref, start, end = [torch.tensor(v, device=device)[:, None] for v in (refs, starts, ends)]
    pos = torch.arange(max(ends), device=device)[None, :]
    reference, active = pos < ref, (pos >= start) & (pos < end)
    prefix_blocks = (ref + size - 1) // size
    generated = pos - ref
    offset = torch.where(generated < 8, 0, 1 + (generated - 8) // size)
    ids = torch.where(reference, pos // size + 1, prefix_blocks + offset + 1)
    ids = torch.where(pos < end, ids, ids.masked_fill(~active, 0).amax(1, keepdim=True) + 1)
    clean = batch['latent'][:, :max(ends)].to(device).masked_fill((pos >= end).unsqueeze(-1), 0)
    z = torch.where(active.unsqueeze(-1), torch.randn_like(clean), clean)
    return z, reference, active, ids, batch['duration'].to(device)


@torch.no_grad()
def teacher_step(teacher, z, text, lens, times, ids, duration, reference, active):
    null = z.masked_fill(reference.unsqueeze(-1), 0)
    both, no_text, no_ref = teacher(
        torch.cat((z, z, null)), text, times.repeat(3, 1), lens, ids.repeat(3, 1),
        duration=duration.repeat(3)).chunk(3)
    flow = no_text + 5 * (both - no_text) + 2 * (both - no_ref)
    return flow.masked_fill(~active.unsqueeze(-1), 0)
