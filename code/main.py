import argparse
import datetime
import gc
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import wandb
from timm.scheduler.cosine_lr import CosineLRScheduler
from timm.utils import AverageMeter
from torch.profiler import ProfilerActivity, profile, record_function
from torcheval.metrics.functional import r2_score

from .config import CONFIG, get_config
from .data import build_loader
from .loss import L1Loss
from .models import build_model
from .utils.boundary import BASE_PERIOD, EDGE_CROP, FOLD_PERIODS, BoundaryProfile
from .utils.checkpoint import auto_resume_helper, load_checkpoint, save_checkpoint
from .utils.my_logging import init_logger
from .utils.visualization import (
    _ERROR_HIST_BINS,
    _ERROR_RANGE,
    _LABEL_BINS,
    _MAX_VIS_HEIGHT,
    _SCATTER_BINS,
    ALS_COLORS,
    _allreduce_numpy,
    _update_hists,
    plot_binned_error_distribution,
    plot_binned_error_distribution_overlay,
    plot_scatter_heatmap,
    plot_scatter_heatmap_diff,
    sentinel2_rgb,
    visualize_als,
    visualize_predictions,
)
from .utils.wandb import wandb_condition


def parse_option():
    parser = argparse.ArgumentParser("Training script", add_help=False)
    parser.add_argument(
        "--cfg",
        type=str,
        required=True,
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs.",
        default=None,
        nargs="+",
    )

    # Easy config modification
    parser.add_argument("--batch-size", type=int, help="batch size for single GPU")
    parser.add_argument("--data-path", type=str, help="path to dataset")
    parser.add_argument("--resume", help="resume from checkpoint")
    parser.add_argument(
        "--use-checkpoint",
        action="store_true",
        help="whether to use gradient checkpointing to save memory",
    )
    parser.add_argument(
        "--output",
        default="output",
        type=str,
        metavar="PATH",
        help="root of output folder, the full path is <output>/<model_name>/<tag> (default: output)",
    )
    parser.add_argument("--tag", help="tag of experiment")
    parser.add_argument("--eval", action="store_true", help="Perform evaluation only")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Find optimal batch size. Run on the same node configuration (GPU, CPUs, storage) as intended for training.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark forward/backward pass timing and memory",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        help="local rank for DistributedDataParallel",
        default=int(os.environ.get("LOCAL_RANK", 0)),
    )

    args, unparsed = parser.parse_known_args()
    config = get_config(args)

    return args, config


def main(config: CONFIG):
    if wandb_condition(config):
        wandb.init(
            entity="sligensa",
            project="pixel-level-vit-europe",
            dir=os.path.join(config.OUTPUT),
            name=f"{config.MODEL.NAME}_{config.TAG}",
            config=config,
        )
        wandb.define_metric("samples_seen", hidden=True)
        wandb.define_metric("*", step_metric="samples_seen")
        wandb.define_metric("epoch", hidden=True)
        wandb.define_metric("epoch/*", step_metric="epoch")
        wandb.define_metric("qualitative_val/*", step_metric="epoch")
        wandb.define_metric("als_quantitative/*", step_metric="epoch")
        wandb.define_metric("als_quantitative_both_valid/*", step_metric="epoch")
        wandb.define_metric("als_qualitative/*", step_metric="epoch")

    dataset_train, dataset_val, data_loader_train, data_loader_val = build_loader(
        config
    )
    is_als_eval = config.DATA.DATASET == "open-canopy"

    model = build_model(config)
    model.cuda()
    logger.info(f"[{config.LOCAL_RANK}/{dist.get_rank()}] Built model")

    encoder_params = sum(
        p.numel() for p in model.encoder.parameters() if p.requires_grad
    )
    decoder_params = sum(
        p.numel() for p in model.decoder.parameters() if p.requires_grad
    )
    total_params = encoder_params + decoder_params

    logger.info(
        f"PARAMETERS Encoder: {encoder_params:,}, Decoder: {decoder_params:,} Total: {total_params:,}"
    )

    optimizer = build_optimizer(config, model)
    logger.info(f"[{config.LOCAL_RANK}/{dist.get_rank()}] Built optimizer")

    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[config.LOCAL_RANK],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )

    if wandb_condition(config):
        wandb.watch(model, log=None)

    n_iter_per_epoch = len(data_loader_train) if data_loader_train is not None else 1
    lr_scheduler = build_scheduler(config, optimizer, n_iter_per_epoch)
    logger.info(f"[{config.LOCAL_RANK}/{dist.get_rank()}] Built lr scheduler")

    criterion = L1Loss()

    if config.BENCHMARK_MODE:
        benchmark_model(config, model, criterion, data_loader_train, optimizer)
        dist.destroy_process_group()
        return

    if config.DEBUG_MODE:
        debug_model(config, model, criterion, data_loader_train, optimizer)
        dist.destroy_process_group()
        return

    min_l1 = float("inf")

    if config.TRAIN.AUTO_RESUME:
        resume_file = auto_resume_helper(config.OUTPUT)
        if resume_file:
            if config.MODEL.RESUME:
                logger.warning(
                    f"Auto-resume changing resume file from {config.MODEL.RESUME} to {resume_file}"
                )
            config.defrost()
            config.MODEL.RESUME = resume_file
            config.freeze()
        else:
            logger.info(f"No checkpoint found in {config.OUTPUT}, ignoring auto resume")

    samples_seen = 0

    if config.MODEL.RESUME:
        load_checkpoint(config, model.module, optimizer, lr_scheduler)
        samples_seen = config.TRAIN.SAMPLES_SEEN
        if is_als_eval:
            validate_als(
                config,
                data_loader_val,
                model,
                samples_seen,
                epoch=config.TRAIN.START_EPOCH - 1,
            )
            visualize_als(
                config,
                model,
                dataset_val,
                samples_seen,
                epoch=config.TRAIN.START_EPOCH - 1,
            )
        else:
            loss = validate(
                config,
                data_loader_val,
                model,
                samples_seen,
                epoch=config.TRAIN.START_EPOCH - 1,
            )
            visualize_predictions(
                config,
                model,
                dataset_val,
                samples_seen,
                epoch=config.TRAIN.START_EPOCH - 1,
            )
            logger.info(f"Loss of loaded model: {loss:.4f}")
        if config.EVAL_MODE:
            if wandb_condition(config):
                wandb.finish()
            dist.destroy_process_group()
            return
        torch.cuda.empty_cache()
        gc.collect()

    if is_als_eval:
        logger.error(
            "open-canopy dataset requires EVAL_MODE with a --resume checkpoint"
        )
        if wandb_condition(config):
            wandb.finish()
        dist.destroy_process_group()
        return

    logger.info("Starting training")
    start_time = time.time()

    for epoch in range(config.TRAIN.START_EPOCH, config.TRAIN.EPOCHS):
        data_loader_train.sampler.set_epoch(epoch)
        samples_seen = train_one_epoch(
            config,
            model,
            criterion,
            data_loader_train,
            optimizer,
            lr_scheduler,
            epoch,
            samples_seen,
        )
        loss = validate(config, data_loader_val, model, samples_seen, epoch=epoch)
        visualize_predictions(config, model, dataset_val, samples_seen, epoch=epoch)
        min_l1 = min(min_l1, loss)
        logger.info(f"L1 loss (val): {loss:.4f}. Minimum L1 loss: {min_l1:.4f}.")
        if dist.get_rank() == 0:
            save_checkpoint(
                config, model.module, optimizer, lr_scheduler, epoch, samples_seen
            )
        dist.barrier()
        torch.cuda.empty_cache()
        gc.collect()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info(f"Training time {total_time_str}")

    if wandb_condition(config):
        wandb.finish()

    dist.destroy_process_group()


def _reduce_loss(loss: torch.Tensor, meter, n: int) -> None:
    valid = torch.tensor(0.0 if torch.isnan(loss) else 1.0, device=loss.device)
    loss_sum = torch.nan_to_num(loss, nan=0.0)
    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(valid, op=dist.ReduceOp.SUM)
    if valid.item() > 0:
        meter.update((loss_sum / valid).item(), n)


def _gather_r2(all_out: list, all_tgt: list) -> float:
    local_out = torch.cat(all_out).cpu()
    local_tgt = torch.cat(all_tgt).cpu()
    if dist.get_world_size() == 1:
        if local_out.numel() == 0:
            return float("nan")
        return r2_score(input=local_out, target=local_tgt).item()
    gathered_out: list = [None] * dist.get_world_size()
    gathered_tgt: list = [None] * dist.get_world_size()
    dist.all_gather_object(gathered_out, local_out)
    dist.all_gather_object(gathered_tgt, local_tgt)
    combined_out = torch.cat(gathered_out)
    combined_tgt = torch.cat(gathered_tgt)
    if combined_out.numel() == 0:
        return float("nan")
    return r2_score(input=combined_out, target=combined_tgt).item()


def train_one_epoch(
    config, model, criterion, data_loader, optimizer, lr_scheduler, epoch, samples_seen
):
    model.train()
    optimizer.zero_grad()

    num_steps = len(data_loader)
    batch_time = AverageMeter()
    loss_meter = AverageMeter()
    norm_meter = AverageMeter()

    start = time.time()
    end = time.time()

    for idx, (samples, targets) in enumerate(data_loader):
        batch_size = samples.size(0)
        samples_seen += batch_size * dist.get_world_size()

        samples = samples.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        outputs = model(samples)
        loss = criterion(outputs, targets)
        # L1Loss returns a detached nan tensor when the whole batch has no valid
        # labels (all targets == 0). Replace with a zero-loss that keeps DDP's
        # allreduce in sync while producing no gradient signal.
        has_valid_labels = loss.grad_fn is not None
        if not has_valid_labels:
            loss = outputs.sum() * 0.0
        optimizer.zero_grad()
        loss.backward()
        if config.TRAIN.CLIP_GRAD:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.TRAIN.CLIP_GRAD
            )
        else:
            grad_norm = 0.0

        optimizer.step()
        lr_scheduler.step_update(epoch * len(data_loader) + idx)

        torch.cuda.synchronize()

        if has_valid_labels:
            loss_meter.update(loss.item(), targets.size(0))
        norm_meter.update(grad_norm)
        batch_time.update(time.time() - end)
        end = time.time()

        if samples_seen % config.PRINT_FREQ < batch_size or idx == num_steps - 1:
            lr = optimizer.param_groups[0]["lr"]
            etas = batch_time.avg * (num_steps - idx)
            logger.info(
                f"[Train - {idx+1}/{num_steps} | {epoch}/{config.TRAIN.EPOCHS}]\t"
                f"ETA {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t"
                f"Loss {loss_meter.avg:.4f}\t"
            )

            if wandb_condition(config):
                wandb.log(
                    {
                        "samples_seen": samples_seen,
                        "train/l1_loss": loss_meter.val,
                        "train/l1_loss_avg": loss_meter.avg,
                        "train/grad_norm": norm_meter.val,
                        "train/grad_norm_avg": norm_meter.avg,
                        "train/epoch": epoch,
                        "train/lr": lr,
                        "train/eta_minutes": float(etas / 60),
                        "train/time_per_instance": batch_time.val
                        / config.DATA.BATCH_SIZE,
                        "train/time_per_instance_avg": batch_time.avg
                        / config.DATA.BATCH_SIZE,
                        "train/time_per_batch": batch_time.val,
                        "train/time_per_batch_avg": batch_time.avg,
                    }
                )

    if wandb_condition(config):
        wandb.log(
            {
                "samples_seen": samples_seen,
                "epoch/loss_train": loss_meter.avg,
            }
        )
    epoch_time = time.time() - start
    logger.info(
        f"Epoch {epoch} training took {datetime.timedelta(seconds=int(epoch_time))}"
    )

    return samples_seen


def benchmark_model(
    config,
    model,
    criterion,
    data_loader,
    optimizer,
    n_warmup: int = 20,
    n_active: int = 1000,
):
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    device = torch.device("cuda")
    model.train()

    # Use a single, fixed batch so the input itself doesn't add variance.
    samples, targets = next(iter(data_loader))
    samples = samples.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    fwd_start = [torch.cuda.Event(enable_timing=True) for _ in range(n_active)]
    fwd_end = [torch.cuda.Event(enable_timing=True) for _ in range(n_active)]
    bwd_start = [torch.cuda.Event(enable_timing=True) for _ in range(n_active)]
    bwd_end = [torch.cuda.Event(enable_timing=True) for _ in range(n_active)]
    opt_start = [torch.cuda.Event(enable_timing=True) for _ in range(n_active)]
    opt_end = [torch.cuda.Event(enable_timing=True) for _ in range(n_active)]

    # ---------- Warmup (no measurement) ----------
    # optimizer.step() runs here too: AdamW allocates its exp_avg/exp_avg_sq
    # buffers lazily on the first step, so without it the measured peak memory
    # would miss two full copies of the parameters.
    for _ in range(n_warmup):
        outputs = model(samples)
        loss = criterion(outputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()

    # ---------- Timed run (no profiler overhead) ----------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for i in range(n_active):
        fwd_start[i].record()
        outputs = model(samples)
        loss = criterion(outputs, targets)
        fwd_end[i].record()

        bwd_start[i].record()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        bwd_end[i].record()

        opt_start[i].record()
        optimizer.step()
        opt_end[i].record()

    torch.cuda.synchronize()  # events are async — must sync before reading

    peak_mem_bytes = torch.cuda.max_memory_allocated()
    fwd_ms = np.array([s.elapsed_time(e) for s, e in zip(fwd_start, fwd_end)])
    bwd_ms = np.array([s.elapsed_time(e) for s, e in zip(bwd_start, bwd_end)])
    opt_ms = np.array([s.elapsed_time(e) for s, e in zip(opt_start, opt_end)])

    results = {
        "n_active": n_active,
        "batch_size": int(samples.shape[0]),
        "fwd_mean_ms": float(fwd_ms.mean()),
        "fwd_std_ms": float(fwd_ms.std(ddof=1)),
        "bwd_mean_ms": float(bwd_ms.mean()),
        "bwd_std_ms": float(bwd_ms.std(ddof=1)),
        # Reported separately: the figure's "training step" is fwd + bwd, but the
        # step has to run for the peak memory below to include the AdamW state.
        "opt_mean_ms": float(opt_ms.mean()),
        "opt_std_ms": float(opt_ms.std(ddof=1)),
        "peak_mem_MiB": peak_mem_bytes / 1024**2,
        "fwd_ms_raw": fwd_ms,  # keep raw samples for plotting / sanity
        "bwd_ms_raw": bwd_ms,
        "opt_ms_raw": opt_ms,
    }

    print(results)

    results["fwd_ms_raw"] = results["fwd_ms_raw"].tolist()
    results["bwd_ms_raw"] = results["bwd_ms_raw"].tolist()
    results["opt_ms_raw"] = results["opt_ms_raw"].tolist()
    with open(os.path.join(config.OUTPUT, "benchmark_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    return


def debug_model(config: CONFIG, model, criterion, data_loader, optimizer):
    n_warmup_images = 256
    n_measure_images = 256 * 4

    batch_sizes = [2**i for i in range(9)]
    dataset = data_loader.dataset
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()

    results = []

    for bs in batch_sizes:
        n_warmup = max(1, n_warmup_images // bs)
        n_measure = max(1, n_measure_images // bs)
        n_total = n_warmup + n_measure

        logger.info(
            f"Testing batch_size={bs} "
            f"(warmup={n_warmup} batches, measure={n_measure} batches)"
        )

        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            sampler=sampler,
            batch_size=bs,
            num_workers=config.DATA.NUM_WORKERS,
            persistent_workers=False,
            pin_memory=config.DATA.PIN_MEMORY,
            drop_last=True,
        )

        if len(loader) < n_total:
            logger.warning(
                f"Only {len(loader)} batches for bs={bs}, need {n_total}. Stopping."
            )
            break

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()

        compute_times = []
        total_times = []

        try:
            model.train()
            data_iter = iter(loader)

            for i in range(n_total):
                iter_start = time.time()
                samples, targets = next(data_iter)
                data_ready = time.time()

                samples = samples.cuda(non_blocking=True)
                targets = targets.cuda(non_blocking=True)
                outputs = model(samples)
                loss = criterion(outputs, targets)
                if loss.grad_fn is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                torch.cuda.synchronize()

                compute_done = time.time()

                if i >= n_warmup:
                    compute_times.append(compute_done - data_ready)
                    total_times.append(compute_done - iter_start)

                del samples, targets, outputs, loss

            peak_mem = torch.cuda.max_memory_reserved()
            avg_compute = float(np.mean(compute_times))
            avg_total = float(np.mean(total_times))

            results.append(
                {
                    "batch_size": bs,
                    "avg_compute_ms": avg_compute * 1000,
                    "avg_total_ms": avg_total * 1000,
                    "peak_memory_MiB": float(peak_mem / 1024**2),
                    "throughput_samples_per_sec": float(bs / avg_total),
                    "compute_ratio": (
                        float(avg_compute / avg_total) if avg_total > 0 else 1.0
                    ),
                    "oom": False,
                }
            )

            logger.info(
                f"  bs={bs}: compute={results[-1]['avg_compute_ms']:.1f}ms, "
                f"total={results[-1]['avg_total_ms']:.1f}ms, "
                f"mem={results[-1]['peak_memory_MiB']:.0f}MiB, "
                f"throughput={results[-1]['throughput_samples_per_sec']:.1f} sampleimg/s"
            )

        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(
                e, torch.cuda.OutOfMemoryError
            ):
                logger.warning(f"OOM at batch_size={bs}")
                results.append({"batch_size": bs, "oom": True})
                torch.cuda.empty_cache()
                gc.collect()
                break
            raise

        del loader, sampler

    valid = [r for r in results if not r["oom"]]
    optimal_bs = None
    optimal_reason = ""

    if valid:
        optimal_r = max(valid, key=lambda r: r["throughput_samples_per_sec"])
        optimal_bs = optimal_r["batch_size"]
        optimal_reason = (
            f"Highest throughput: {optimal_r['throughput_samples_per_sec']:.1f} img/s"
        )
        if optimal_r["compute_ratio"] < 0.5:
            optimal_reason += (
                f". CPU-bound at bs={optimal_bs} "
                f"(compute ratio: {optimal_r['compute_ratio'] * 100:.0f}%). "
                f"Consider increasing NUM_WORKERS or using faster storage."
            )

    header = (
        f"{'BS':>6} | {'Compute (ms)':>14} | {'Total (ms)':>14} | "
        f"{'Peak Mem (MiB)':>16} | {'Throughput (img/s)':>18} | {'Compute %':>10} | {'OOM':>4}"
    )
    lines = [
        "=" * len(header),
        "BATCH SIZE OPTIMIZATION REPORT",
        "=" * len(header),
        "",
        f"Model: {config.MODEL.NAME}",
        f"Image size: {config.DATA.IMG_SIZE}x{config.DATA.IMG_SIZE}",
        f"Num workers: {config.DATA.NUM_WORKERS}",
        f"Warmup images (excluded): {n_warmup_images}",
        f"Measured images: {n_measure_images}",
        "",
        header,
        "-" * len(header),
    ]

    for r in results:
        if r["oom"]:
            lines.append(
                f"{r['batch_size']:>6} | {'—':>14} | {'—':>14} | "
                f"{'—':>16} | {'—':>18} | {'—':>10} | {'YES':>4}"
            )
        else:
            lines.append(
                f"{r['batch_size']:>6} | "
                f"{r['avg_compute_ms']:>11.1f} ms | "
                f"{r['avg_total_ms']:>11.1f} ms | "
                f"{r['peak_memory_MiB']:>13.0f} MB | "
                f"{r['throughput_samples_per_sec']:>14.1f} img/s | "
                f"{r['compute_ratio'] * 100:>8.1f}% | "
                f"{'':>4}"
            )

    lines.extend(
        [
            "",
            f"RECOMMENDED BATCH SIZE: {optimal_bs}",
            f"Reason: {optimal_reason}",
            "",
        ]
    )

    report = "\n".join(lines)
    logger.info("\n" + report)

    report_path = os.path.join(config.OUTPUT, "batch_size_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    json_path = os.path.join(config.OUTPUT, "batch_size_report.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "results": results,
                "optimal_batch_size": optimal_bs,
                "reason": optimal_reason,
            },
            f,
            indent=2,
        )

    logger.info(f"Reports saved to {report_path} and {json_path}")


def _save_boundary_summary(config: CONFIG, boundary: BoundaryProfile):
    """Merge, persist and summarise the patch-seam profile.

    Returns the per-P summary on rank 0 (``None`` elsewhere). ``result()`` is
    collective, so it has to run on *every* rank.
    """
    out = boundary.result()
    if out is None:
        return None

    # Which fold is the model's own, and how the profile was accumulated —
    # the report needs both to read the rest of the file.
    out = {
        "period": config.MODEL.ENCODER.PATCH_SIZE,
        "profile_period": BASE_PERIOD,
        "edge_crop": EDGE_CROP,
        **out,
    }
    with open(os.path.join(config.OUTPUT, "als_boundary.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def _make_criteria():
    return [
        (L1Loss(), AverageMeter()),
        (L1Loss(lower_threshold=5), AverageMeter()),
        (L1Loss(lower_threshold=7), AverageMeter()),
        (L1Loss(lower_threshold=10), AverageMeter()),
        (L1Loss(lower_threshold=20), AverageMeter()),
        (L1Loss(lower_threshold=30), AverageMeter()),
    ]


@torch.no_grad()
def validate(config: CONFIG, data_loader, model, samples_seen: int = 0, epoch: int = 0):
    criteria = _make_criteria()

    model.eval()

    batch_time = AverageMeter()

    all_outputs = []
    all_targets = []

    scatter_hist = np.zeros((_SCATTER_BINS, _SCATTER_BINS), dtype=np.int64)
    binned_error_hists = np.zeros((len(_LABEL_BINS), _ERROR_HIST_BINS), dtype=np.int64)

    images_seen = 0
    end = time.time()
    for idx, (images, targets, _) in enumerate(data_loader):
        batch_size = images.size(0)
        images_seen += batch_size

        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        outputs = model(images)

        for _crit, _meter in criteria:
            _reduce_loss(_crit(outputs, targets), _meter, targets.size(0))

        # Accumulate for R² and compact histograms — valid GEDI labels only
        mask = targets > 0
        preds_cpu = outputs[mask].detach().float().cpu()
        labels_cpu = targets[mask].float().cpu()
        all_outputs.append(preds_cpu)
        all_targets.append(labels_cpu)
        _update_hists(
            preds_cpu.numpy(), labels_cpu.numpy(), scatter_hist, binned_error_hists
        )

        batch_time.update(time.time() - end)
        end = time.time()

        if images_seen % config.PRINT_FREQ < batch_size or idx == len(data_loader) - 1:
            m_all, m5, m7, m10, m20, m30 = [m for _, m in criteria]
            logger.info(
                f"[Val - {idx+1}/{len(data_loader)}]\t"
                f"Loss {m_all.avg:.4f}\t"
                f"(>5m) {m5.avg:.4f}\t"
                f"(>7m) {m7.avg:.4f}\t"
                f"(>10m) {m10.avg:.4f}\t"
                f"(>20m) {m20.avg:.4f}\t"
                f"(>30m) {m30.avg:.4f}"
            )
        del images, targets, outputs, preds_cpu, labels_cpu
        torch.cuda.empty_cache()
        gc.collect()

    r2 = _gather_r2(all_outputs, all_targets)
    del all_outputs, all_targets
    torch.cuda.empty_cache()

    scatter_hist = _allreduce_numpy(scatter_hist)
    binned_error_hists = _allreduce_numpy(binned_error_hists)

    m_all, m5, m7, m10, m20, m30 = [m for _, m in criteria]
    if wandb_condition(config):
        fig_scatter = plot_scatter_heatmap(
            scatter_hist, _MAX_VIS_HEIGHT, mae=m_all.avg, r2=r2
        )
        fig_binned = plot_binned_error_distribution(binned_error_hists, _LABEL_BINS)
        wandb.log(
            {
                "samples_seen": samples_seen,
                "epoch": epoch,
                "epoch/l1_loss": m_all.avg,
                "epoch/l1_gt5m": m5.avg,
                "epoch/l1_gt7m": m7.avg,
                "epoch/l1_gt10m": m10.avg,
                "epoch/l1_gt20m": m20.avg,
                "epoch/l1_gt30m": m30.avg,
                "epoch/r2": r2,
                "epoch/time_per_instance_avg": batch_time.avg / config.DATA.BATCH_SIZE,
                "epoch/scatter_heatmap": wandb.Image(fig_scatter),
                "epoch/binned_error_dist": wandb.Image(fig_binned),
            }
        )
        plt.close(fig_scatter)
        plt.close(fig_binned)

    return m_all.avg


@torch.no_grad()
def validate_als(
    config: CONFIG, data_loader, model, samples_seen: int = 0, epoch: int = 0
):
    # OpenCanopy GEDI labels are in cm, ALS in dm — convert both to m (model predicts in m)
    tracks = {
        name: dict(
            mask_key=mk,
            label_key=lk,
            criteria=_make_criteria(),
            all_preds=[],
            all_targets=[],
            scatter_hist=np.zeros((_SCATTER_BINS, _SCATTER_BINS), dtype=np.int64),
            binned_error_hists=np.zeros(
                (len(_LABEL_BINS), _ERROR_HIST_BINS), dtype=np.int64
            ),
        )
        for name, mk, lk in [
            ("gedi", "gedi", "gedi"),
            ("als", "als", "als"),
            ("gedi_both", "both", "gedi"),
            ("als_both", "both", "als"),
        ]
    }
    model.eval()
    # Patch seams only exist for the patch-embedding encoders; the baselines are
    # either plain CNNs or hard-code their own patch size, so they are skipped.
    boundary = (
        None if config.MODEL.ENCODER.TYPE.upper() == "BASELINE" else BoundaryProfile()
    )
    batch_time = AverageMeter()
    images_seen = 0
    end = time.time()

    for idx, (images, gedi_targets, als_targets, _) in enumerate(data_loader):
        batch_size = images.size(0)
        images_seen += batch_size
        images = images.cuda(non_blocking=True)
        gedi_targets = gedi_targets.cuda(non_blocking=True) / 100.0  # cm → m
        als_targets = als_targets.cuda(non_blocking=True) / 10.0  # dm → m
        outputs = model(images)

        # Patch-seam profiles run on the *uncropped* output: the C=5 crop below
        # would rotate the offset phase by 5 mod P.
        if boundary is not None:
            boundary.update(outputs, als_targets)

        C = 5  # Drop the outer 5 pixels before computing metrics, as we don't have GEDI labels there
        outputs = outputs[:, C:-C, C:-C]
        gedi_targets = gedi_targets[:, C:-C, C:-C]
        als_targets = als_targets[:, C:-C, C:-C]

        masks = {
            "gedi": gedi_targets > 0,
            "als": als_targets > 0,
            "both": (gedi_targets > 0) & (als_targets > 0),
        }
        label_tensors = {"gedi": gedi_targets, "als": als_targets}

        for t in tracks.values():
            mask = masks[t["mask_key"]]
            label = label_tensors[t["label_key"]]
            for _crit, _meter in t["criteria"]:
                _reduce_loss(_crit(outputs[mask], label[mask]), _meter, label.size(0))
            preds_cpu = outputs[mask].detach().float().cpu()
            labels_cpu = label[mask].float().cpu()
            t["all_preds"].append(preds_cpu)
            t["all_targets"].append(labels_cpu)
            _update_hists(
                preds_cpu.numpy(),
                labels_cpu.numpy(),
                t["scatter_hist"],
                t["binned_error_hists"],
            )

        batch_time.update(time.time() - end)
        end = time.time()

        if images_seen % config.PRINT_FREQ < batch_size or idx == len(data_loader) - 1:
            logger.info(
                f"[ALS Val - {idx+1}/{len(data_loader)}]\t"
                f"GEDI L1 {tracks['gedi']['criteria'][0][1].avg:.4f}\t"
                f"ALS L1 {tracks['als']['criteria'][0][1].avg:.4f}"
            )

        del images, gedi_targets, als_targets, outputs
        torch.cuda.empty_cache()
        gc.collect()

    for t in tracks.values():
        t["r2"] = _gather_r2(t["all_preds"], t["all_targets"])
        del t["all_preds"], t["all_targets"]
        t["scatter_hist"] = _allreduce_numpy(t["scatter_hist"])
        t["binned_error_hists"] = _allreduce_numpy(t["binned_error_hists"])
    torch.cuda.empty_cache()

    boundary_summary = (
        None if boundary is None else _save_boundary_summary(config, boundary)
    )

    def _unpack(name):
        return [m for _, m in tracks[name]["criteria"]]

    gm_all, gm5, gm7, gm10, gm20, gm30 = _unpack("gedi")
    am_all, am5, am7, am10, am20, am30 = _unpack("als")
    gbv_all, gbv5, gbv7, gbv10, gbv20, gbv30 = _unpack("gedi_both")
    abv_all, abv5, abv7, abv10, abv20, abv30 = _unpack("als_both")

    logger.info(
        f"ALS Evaluation — "
        f"GEDI L1: {gm_all.avg:.4f}, R²: {tracks['gedi']['r2']:.4f} | "
        f"GEDI (>5m): {gm5.avg:.4f}, (>7m): {gm7.avg:.4f}, (>10m): {gm10.avg:.4f}, "
        f"(>20m): {gm20.avg:.4f}, (>30m): {gm30.avg:.4f} | "
        f"ALS L1: {am_all.avg:.4f}, R²: {tracks['als']['r2']:.4f} | "
        f"ALS (>5m): {am5.avg:.4f}, (>7m): {am7.avg:.4f}, (>10m): {am10.avg:.4f}, "
        f"(>20m): {am20.avg:.4f}, (>30m): {am30.avg:.4f} | "
        f"[Both valid] GEDI L1: {gbv_all.avg:.4f}, R²: {tracks['gedi_both']['r2']:.4f} | "
        f"ALS L1: {abv_all.avg:.4f}, R²: {tracks['als_both']['r2']:.4f}"
    )

    if boundary_summary is not None:
        period = config.MODEL.ENCODER.PATCH_SIZE
        if period not in FOLD_PERIODS:
            logger.warning(
                f"Boundary period P={period} is not one of {FOLD_PERIODS}; see "
                f"als_boundary.json for the folds that were computed."
            )
        else:
            b = boundary_summary[f"P{period}"]
            logger.info(
                f"Boundary — P: {period}, peak offset: {b['peak_offset']}, "
                f"boundary/interior ratio: {b['boundary_interior_ratio']:.4f}, "
                f"excess: {b['boundary_excess']:.4f} m"
            )
            if b["peak_offset"] != period - 1:
                logger.warning(
                    f"Seam offset {b['peak_offset']} differs from the expected "
                    f"P-1={period - 1}; check how patch embedding, upsampling "
                    f"and padding compose for this model."
                )

    if dist.get_rank() == 0:
        g, a, gb, ab = (
            tracks["gedi"],
            tracks["als"],
            tracks["gedi_both"],
            tracks["als_both"],
        )
        np.savez(
            os.path.join(config.OUTPUT, "als_eval_histograms.npz"),
            scatter_hist_als=a["scatter_hist"],
            scatter_hist_gedi=g["scatter_hist"],
            scatter_hist_als_both=ab["scatter_hist"],
            scatter_hist_gedi_both=gb["scatter_hist"],
            binned_error_hists_als=a["binned_error_hists"],
            binned_error_hists_gedi=g["binned_error_hists"],
            binned_error_hists_als_both=ab["binned_error_hists"],
            binned_error_hists_gedi_both=gb["binned_error_hists"],
            scatter_max=np.float64(_MAX_VIS_HEIGHT),
            scatter_bins=np.int64(_SCATTER_BINS),
            error_range=np.array(_ERROR_RANGE),
            error_hist_bins=np.int64(_ERROR_HIST_BINS),
            label_bins=np.array(_LABEL_BINS),
            mae_als=np.float64(am_all.avg),
            r2_als=np.float64(a["r2"]),
            mae_gedi=np.float64(gm_all.avg),
            r2_gedi=np.float64(g["r2"]),
            mae_als_both=np.float64(abv_all.avg),
            r2_als_both=np.float64(ab["r2"]),
            mae_gedi_both=np.float64(gbv_all.avg),
            r2_gedi_both=np.float64(gb["r2"]),
        )

    if wandb_condition(config):
        g, a, gb, ab = (
            tracks["gedi"],
            tracks["als"],
            tracks["gedi_both"],
            tracks["als_both"],
        )

        def _metrics(prefix, label_prefix, meters, r2_val):
            m_all, m5, m7, m10, m20, m30 = meters
            return {
                f"{prefix}/{label_prefix}_l1": m_all.avg,
                f"{prefix}/{label_prefix}_l1_gt5m": m5.avg,
                f"{prefix}/{label_prefix}_l1_gt7m": m7.avg,
                f"{prefix}/{label_prefix}_l1_gt10m": m10.avg,
                f"{prefix}/{label_prefix}_l1_gt20m": m20.avg,
                f"{prefix}/{label_prefix}_l1_gt30m": m30.avg,
                f"{prefix}/{label_prefix}_r2": r2_val,
            }

        figs = {
            "als_quantitative/gedi_scatter_heatmap": plot_scatter_heatmap(
                g["scatter_hist"],
                _MAX_VIS_HEIGHT,
                mae=gm_all.avg,
                r2=g["r2"],
                xlabel="GEDI Label (m)",
                ylabel="Prediction (m)",
                title="GEDI: Label vs Prediction",
            ),
            "als_quantitative/gedi_binned_error_dist": plot_binned_error_distribution(
                g["binned_error_hists"],
                _LABEL_BINS,
                title="GEDI Binned Error Distribution",
            ),
            "als_quantitative/als_scatter_heatmap": plot_scatter_heatmap(
                a["scatter_hist"],
                _MAX_VIS_HEIGHT,
                mae=am_all.avg,
                r2=a["r2"],
                xlabel="ALS Label (m)",
                ylabel="Prediction (m)",
                title="ALS: Label vs Prediction",
            ),
            "als_quantitative/als_binned_error_dist": plot_binned_error_distribution(
                a["binned_error_hists"],
                _LABEL_BINS,
                title="ALS Binned Error Distribution",
                colors=ALS_COLORS,
            ),
            "als_quantitative/als_gedi_scatter_heatmap": plot_scatter_heatmap_diff(
                a["scatter_hist"],
                g["scatter_hist"],
                _MAX_VIS_HEIGHT,
                title="ALS − GEDI Density Difference",
            ),
            "als_quantitative/als_gedi_binned_error_dist": plot_binned_error_distribution_overlay(
                a["binned_error_hists"],
                g["binned_error_hists"],
                _LABEL_BINS,
                title="Binned Error Distribution: ALS vs GEDI",
            ),
            "als_quantitative_both_valid/gedi_scatter_heatmap": plot_scatter_heatmap(
                gb["scatter_hist"],
                _MAX_VIS_HEIGHT,
                mae=gbv_all.avg,
                r2=gb["r2"],
                xlabel="GEDI Label (m)",
                ylabel="Prediction (m)",
                title="GEDI: Label vs Prediction (both valid)",
            ),
            "als_quantitative_both_valid/gedi_binned_error_dist": plot_binned_error_distribution(
                gb["binned_error_hists"],
                _LABEL_BINS,
                title="GEDI Binned Error Distribution (both valid)",
            ),
            "als_quantitative_both_valid/als_scatter_heatmap": plot_scatter_heatmap(
                ab["scatter_hist"],
                _MAX_VIS_HEIGHT,
                mae=abv_all.avg,
                r2=ab["r2"],
                xlabel="ALS Label (m)",
                ylabel="Prediction (m)",
                title="ALS: Label vs Prediction (both valid)",
            ),
            "als_quantitative_both_valid/als_binned_error_dist": plot_binned_error_distribution(
                ab["binned_error_hists"],
                _LABEL_BINS,
                title="ALS Binned Error Distribution (both valid)",
                colors=ALS_COLORS,
            ),
            "als_quantitative_both_valid/als_gedi_scatter_heatmap": plot_scatter_heatmap_diff(
                ab["scatter_hist"],
                gb["scatter_hist"],
                _MAX_VIS_HEIGHT,
                title="ALS − GEDI Density Difference (both valid)",
            ),
            "als_quantitative_both_valid/als_gedi_binned_error_dist": plot_binned_error_distribution_overlay(
                ab["binned_error_hists"],
                gb["binned_error_hists"],
                _LABEL_BINS,
                title="Binned Error Distribution: ALS vs GEDI (both valid)",
            ),
        }
        wandb.log(
            {
                "samples_seen": samples_seen,
                "epoch": epoch,
                **_metrics(
                    "als_quantitative",
                    "gedi",
                    (gm_all, gm5, gm7, gm10, gm20, gm30),
                    g["r2"],
                ),
                **_metrics(
                    "als_quantitative",
                    "als",
                    (am_all, am5, am7, am10, am20, am30),
                    a["r2"],
                ),
                **_metrics(
                    "als_quantitative_both_valid",
                    "gedi",
                    (gbv_all, gbv5, gbv7, gbv10, gbv20, gbv30),
                    gb["r2"],
                ),
                **_metrics(
                    "als_quantitative_both_valid",
                    "als",
                    (abv_all, abv5, abv7, abv10, abv20, abv30),
                    ab["r2"],
                ),
                **{
                    f"als_boundary/P{P}_{stat}": boundary_summary[f"P{P}"][stat]
                    for P in (FOLD_PERIODS if boundary_summary else ())
                    for stat in ("boundary_interior_ratio", "boundary_excess")
                },
                **{k: wandb.Image(v) for k, v in figs.items()},
            }
        )
        for fig in figs.values():
            plt.close(fig)

    return gm_all.avg


def build_optimizer(config: CONFIG, model):
    skip = {}
    skip_keywords = {}
    if hasattr(model, "no_weight_decay"):
        skip = model.no_weight_decay()
    if hasattr(model, "no_weight_decay_keywords"):
        skip_keywords = model.no_weight_decay_keywords()
    parameters = set_weight_decay(model, skip, skip_keywords)

    opt_lower = config.TRAIN.OPTIMIZER.NAME.lower()
    optimizer = None
    if opt_lower == "adamw":
        optimizer = torch.optim.AdamW(
            params=parameters,
            eps=config.TRAIN.OPTIMIZER.EPS,
            betas=config.TRAIN.OPTIMIZER.BETAS,
            lr=config.TRAIN.BASE_LR,
            weight_decay=config.TRAIN.WEIGHT_DECAY,
        )
    else:
        raise ValueError(f"Optimizer must be adamw, got {opt_lower}")

    return optimizer


def set_weight_decay(model, skip_list=(), skip_keywords=()):
    has_decay, no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # skip frozen weights

        if (
            len(param.shape) == 1
            or name.endswith(".bias")
            or name in skip_list
            or any(keyword in name for keyword in skip_keywords)
        ):
            no_decay.append(param)
            logger.debug(f"{name} has no weight decay")
        else:
            has_decay.append(param)

    return [
        {"params": has_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_scheduler(config: CONFIG, optimizer, n_iter_per_epoch):
    num_steps = int(config.TRAIN.EPOCHS * n_iter_per_epoch)
    warmup_steps = int(config.TRAIN.LR_SCHEDULER.WARMUP_IMAGES / config.DATA.BATCH_SIZE)

    lr_scheduler = None
    if config.TRAIN.LR_SCHEDULER.NAME == "cosine":
        lr_scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_steps,
            lr_min=config.TRAIN.MIN_LR,
            warmup_lr_init=config.TRAIN.WARMUP_LR,
            warmup_t=warmup_steps,
            cycle_limit=1,
            t_in_epochs=False,
        )
    else:
        raise ValueError(
            f"LR Scheduler must be cosine, got {config.TRAIN.LR_SCHEDULER.NAME}"
        )

    return lr_scheduler


if __name__ == "__main__":
    _, config = parse_option()

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        print(f"RANK and WORLD_SIZE in environ: {rank}/{world_size}")
    else:
        rank = -1
        world_size = -1
    torch.cuda.set_device(config.LOCAL_RANK)
    torch.distributed.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=world_size,
        rank=rank,
        # device_id=torch.device(f'cuda:{config.LOCAL_RANK}'),
    )
    torch.distributed.barrier()

    seed = config.SEED + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    config.defrost()
    config.OUTPUT = (
        os.getenv("PT_OUTPUT_DIR") if os.getenv("PT_OUTPUT_DIR") else config.OUTPUT
    )
    config.freeze()

    os.makedirs(config.OUTPUT, exist_ok=True)
    logger = init_logger(
        debug_mode=config.DEBUG_MODE,
        output_dir=config.OUTPUT,
        dist_rank=dist.get_rank(),
        model_name=config.MODEL.NAME,
    )
    logger.info("Logger initialized")

    if dist.get_rank() == 0:
        path = os.path.join(config.OUTPUT, "config.yaml")
        with open(path, "w") as f:
            f.write(config.dump())
        logger.info(f"Configuration saved to {path}")

    logger.info(f"Configuration used for this run: \n {config.dump()}")

    # torch.autograd.set_detect_anomaly(True) # Only for debugging when exploding gradient

    main(config)
