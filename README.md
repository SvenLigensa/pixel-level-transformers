# Pixel-Level Transformers

Code for the paper "Pixel-Level Transformers in Remote Sensing: A Canopy Height Case Study". The task is per-pixel canopy height regression: Given a 12-channel Sentinel-2 patch, predict tree height in metres for every pixel.

<p align="center">
  <img src="codebase.svg" width="720" alt="Architecture of the codebase">
</p>

## Setup

```bash
uv sync
```

## Configs

One YAML per run, under `configs/`. Files compose through a `BASE:` list, so a run config only sets what it changes.

- `configs/<exp>/<run>.yaml` trains on GEDI labels across Europe.
- `configs/<exp>/als/<run>.yaml` evaluates that same run against airborne lidar in France.

## Training

```bash
torchrun --nproc_per_node=2 -m code.main \
    --cfg configs/3_attention/mit_umix_swin_fa.yaml
```

On the cluster, every config has a launcher next to it:

```bash
sbatch configs/3_attention/start_mit_umix_swin_fa.sh
```

Checkpoints and logs go to `<OUTPUT>/<MODEL.NAME>/<TAG>/`. Rerunning the same config resumes from the newest checkpoint it finds there.

## Evaluation

The `als/` configs set `EVAL_MODE` and swap in the lidar dataset. They keep the `MODEL.NAME` and `TAG` of the training run, so they find its checkpoint without being told where it is:

```bash
torchrun --nproc_per_node=2 -m code.main \
    --cfg configs/3_attention/als/mit_umix_swin_fa.yaml
```

Add `--resume path/to/ckpt.pth` to evaluate one specific checkpoint.

## Timing and memory

`--benchmark` times the forward pass, backward pass and optimizer step with CUDA events, records peak memory, and writes `benchmark_results.json`. `--debug` searches for the largest batch size that fits. Run both on the node type you plan to train on, otherwise the numbers mean nothing.

## Overrides

```bash
torchrun --nproc_per_node=2 -m code.main \
    --cfg <config> \
    --data-path /path/to/dataset \
    --opts DATA.BATCH_SIZE 4 TRAIN.BASE_LR 1e-4
```

The dataset paths in `configs/_datasets/` point at my scratch space, so `--data-path` is the one flag you will need anywhere else.
