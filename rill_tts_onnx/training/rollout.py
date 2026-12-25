"""Rollout-aware trajectory warm start."""
import argparse
import json
import os
from pathlib import Path

import torch

from ..torch_model.dfot_audio import create_model
from .distill_data import (
    add_common_arguments, batch_context, teacher_and_encoder, teacher_step, training_batches,
)


def student_rollout(student, z, mask, text, lens, ids, duration, intervals):
    for k in range(intervals):
        flow = student(z, text, torch.where(mask, k / 4, 1.0), lens, ids, duration=duration)
        z = z + flow.masked_fill(~mask.unsqueeze(-1), 0) / 4
    return z


@torch.no_grad()
def teacher_interval(teacher, z, text, lens, ids, duration, ref, mask, left, right):
    # Use the teacher's 25-step grid, clipped to the requested student interval.
    boundaries = [left, *(k for k in range(left + 1, right) if k % 4 == 0), right]
    for a, b in zip(boundaries, boundaries[1:]):
        velocity = teacher_step(teacher, z, text, lens, torch.where(mask, a / 100, 1.0),
                                ids, duration, ref, mask)
        z = z + velocity * ((b - a) / 100)
    return z


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--init', required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(1234)
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    base, teacher, encoder = teacher_and_encoder(args.teacher, device)
    config = base['config']
    student = create_model(config).to(device).train()
    initial = torch.load(args.init, map_location='cpu', mmap=True, weights_only=False)
    if initial['config'] != config or Path(initial['teacher']).resolve() != args.teacher.resolve():
        raise ValueError('Warm parent configuration or teacher differs')
    student.load_state_dict(initial['ema'])
    del initial
    model_config = config['model']
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-5, fused=cuda)
    ema = {key: value.detach().clone() for key, value in student.state_dict().items()}
    loader = training_batches(args, model_config, device, seed=1234)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({'teacher': str(args.teacher.resolve()), 'student_steps': 4,
                      'teacher_steps': 25, 'first_chunk': 8, 'later_chunk': 32, 'updates': args.steps, 'init': str(args.init), 'rollout_start': .25, 'rollout_end': .75, 'history_end': .5}), flush=True)
    for step in range(1, args.steps + 1):
        batch = next(loader)
        z, ref, mask, ids, duration = batch_context(batch, model_config['chunk_size'], device)
        with torch.no_grad():
            text, lens = encoder.encode(batch['captions'])
            text3 = torch.cat((text, torch.zeros_like(text), text))
            lens3 = torch.cat((lens, torch.ones_like(lens), lens))
            interval = torch.randint(4, ()).item()
            ramp = min(step / 500, 1.0)
            current_id = ids.masked_fill(~mask, 0).amax(1, keepdim=True)
            previous = (ids == current_id - 1) & ~ref
            previous &= torch.rand((z.shape[0],1), device=device) < (.5 * ramp)
            if previous.any():
                noisy = torch.where(previous.unsqueeze(-1), torch.randn_like(z), z)
                z = student_rollout(student, noisy, previous, text, lens, ids, duration, 4)
            initial_state = z
            # Locate the two student boundaries inside the fixed teacher grid.
            left = interval * 25
            right = (interval + 1) * 25
            for k in range((right + 3) // 4):
                velocity = teacher_step(teacher, z, text3, lens3,
                                        torch.where(mask, k / 25, 1.0), ids,
                                        duration, ref, mask)
                if 4*k <= left < 4*k + 4:
                    student_input = z + velocity * ((left - 4*k) / 100)
                if 4*k < right <= 4*k + 4:
                    teacher_endpoint = z + velocity * ((right - 4*k) / 100)
                z = z + velocity / 25
            use_student = torch.rand((z.shape[0],), device=device) < (.25 + .5 * ramp)
            if interval == 0:
                use_student.zero_()
            if use_student.any():
                rolled = student_rollout(student, initial_state, mask, text, lens, ids, duration, interval)
                student_input = torch.where(use_student[:, None, None], rolled, student_input)
                local_endpoint = teacher_interval(teacher, student_input, text3, lens3, ids, duration,
                                                  ref, mask, left, right)
                teacher_endpoint = torch.where(use_student[:, None, None], local_endpoint, teacher_endpoint)
            target = (teacher_endpoint - student_input) * 4
        times = torch.where(mask, interval / 4, 1.0)
        optimizer.zero_grad(set_to_none=True)
        prediction = student(student_input, text, times, lens, ids, duration=duration)
        loss = (prediction[mask] - target[mask]).square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for name, value in student.state_dict().items():
                if value.is_floating_point():
                    ema[name].lerp_(value, .01)
                else:
                    ema[name].copy_(value)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps({'step': step, 'loss': loss.item(), 'grad_norm': norm.item(),
                              'batch': z.shape[0], 'student_state_rows': int(use_student.sum()), 'student_history_rows': int(previous.any(1).sum()), 'first_blocks': int(((mask.int().argmax(1)) == ref.sum(1)).sum()), 'target_frames': int(mask.sum()),
                              'peak_gib': round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else 0}),
                  flush=True)
        if step in (10, 100, 250, 500) or step == args.steps:
            ckpt = output / f'warm_{step:06d}.pt'
            temporary = ckpt.with_suffix('.pt.tmp')
            torch.save({'model': student.state_dict(), 'ema': ema, 'ema_text': base['ema_text'],
                        'vocab_sha256': base['vocab_sha256'], 'config': config, 'step': step,
                        'optimizer': optimizer.state_dict(), 'teacher': str(args.teacher.resolve()),
                        'warm_parent': str(args.init), 'distillation': 'trajectory_25to4_fc8_rollout_no_cfg'}, temporary)
            os.replace(temporary, ckpt)
            print(json.dumps({'checkpoint': str(ckpt)}), flush=True)


if __name__ == '__main__':
    main()
