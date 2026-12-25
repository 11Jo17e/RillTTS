# RillTTS training and distillation

The PyTorch text encoder and generator live under `rill_tts_onnx.torch_model`. The [base configuration](../configs/hanzi384.yaml) matches the width-384, depth-8 Hanzi model. The example retains the 400-utterance cap and 40,000-frame budget per GPU. The trainer buckets by sequence length, learns from the original flow-matching task and a clean-reference-prefix task, and applies independent text and reference dropout as specified by the model recipe.

## Base training

Prepare the [latent manifest and matching stats](data.md), then run the trainer with PyTorch. The example uses one CUDA GPU. Adjust batch and frame limits for available memory in a copy of the configuration.

```bash
python -m pip install '.[training]'
torchrun --standalone --nproc-per-node=1 train.py \
  --config configs/hanzi384.yaml --train-manifest ./data/train/train.jsonl \
  --latent-stats configs/redae_latent_stats.json --output ./runs/base
```

Add `--val-manifest` for optional validation or `--stop-step` to save and stop at an earlier absolute step. Resume with the same configuration, data, stats and process count, adding `--resume ./runs/base/last.pt`. Older checkpoints use their recorded configuration and original stats file for exact resume checks. Inference and distillation read the model configuration from the checkpoint.

## Distill a four-step streaming student

The [DMD configuration](../configs/dmd.yaml) follows three stages. The teacher uses 25 steps with text CFG 5 and speech CFG 2. The student uses four steps and a single conditioned pass. Both use eight frames for the first generated block and 32 frames for later blocks.

| Stage | Default recipe |
| --- | --- |
| Trajectory warm-start | Regress to teacher trajectories for 1,000 updates. Save step 500 for the next stage. |
| Rollout warm-start | Start from trajectory step 500 and train for 1,000 updates on a mixture of teacher and student states. |
| DMD | Start from the rollout EMA. Run 500 student updates with five fake-score updates per student update, batch size 32 and gradients through the last two sampling steps. |

```bash
python distill.py --config configs/dmd.yaml --teacher ./runs/base/step_800000.pt \
  --manifest ./data/train/train.jsonl --latent-stats configs/redae_latent_stats.json \
  --output ./runs/hanzi-dmd
```

The recipe saves checkpoints under `warm/`, `rollout/` and `dmd/`. To continue the same DMD run to 2,000 updates, keep the output directory and give the previous DMD checkpoint:

```bash
python distill.py --config configs/dmd.yaml --teacher ./runs/base/step_800000.pt \
  --manifest ./data/train/train.jsonl --latent-stats configs/redae_latent_stats.json \
  --output ./runs/hanzi-dmd --resume-dmd ./runs/hanzi-dmd/dmd/dmd_000500.pt \
  --dmd-steps 2000
```

The DMD checkpoint carries the student EMA, fake-score model, optimizer states and RNG state. Export the resulting EMA with the [ONNX export command](inference.md#export-to-onnx). Load checkpoints from a trusted source.

## Package an EMA checkpoint

Create a compact checkpoint for inference or use as a distillation teacher.

```bash
python package_torch.py ./runs/base/step_800000.pt ./checkpoints/hanzi-base8.pt
```

The destination parent must exist. The compact checkpoint retains the generator EMA, text encoder EMA, vocabulary hash, step and model configuration. Keep the full training checkpoint when you need optimizer and RNG state for resume.
