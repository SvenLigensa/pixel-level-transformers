import os

import numpy as np
import psutil
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, SubsetRandomSampler

from code.config import CONFIG
from code.data.als_dataset.dataset import OpenCanopyDataset
from code.data.europe_dataset.dataset import EuropeCanopyDataset, _build_file_list
from code.utils.my_logging import get_logger


def build_loader(config: CONFIG):
    logger = get_logger()
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()

    num_cpus = max(
        1,
        int(
            os.getenv("SLURM_CPUS_PER_TASK")
            or len(psutil.Process().cpu_affinity())
            or 1
        )
        // num_tasks,
    )

    previous = config.DATA.NUM_WORKERS
    config.defrost()
    config.DATA.NUM_WORKERS = min(num_cpus, config.DATA.NUM_WORKERS)
    config.freeze()
    if previous != config.DATA.NUM_WORKERS:
        logger.warning(
            f"Changed number of workers for the training dataloader from {previous} to {config.DATA.NUM_WORKERS} to match number of CPUs"
        )

    if config.DATA.DATASET == "open-canopy":
        dataset_val = OpenCanopyDataset(
            config.DATA.DATA_PATH,
            img_size=config.DATA.IMG_SIZE,
            val=True,
            include_als=True,
        )
        logger.info(
            f"({config.LOCAL_RANK}/{global_rank}) Built OpenCanopy validation dataset with {len(dataset_val)} patches"
        )

        sampler_val = SubsetRandomSampler(
            np.arange(global_rank, len(dataset_val), num_tasks)
        )

        data_loader_val = DataLoader(
            dataset_val,
            sampler=sampler_val,
            batch_size=config.DATA.BATCH_SIZE,
            shuffle=False,
            num_workers=min(2, config.DATA.NUM_WORKERS),
            persistent_workers=False,
            pin_memory=False,
            drop_last=False,
        )

        logger.info(f"({config.LOCAL_RANK}/{global_rank}) Built dataloaders")

        return None, dataset_val, None, data_loader_val

    elif config.DATA.DATASET == "europe-canopy":
        csv_dir = os.path.join(os.path.dirname(__file__), "europe_dataset")
        all_train_files = _build_file_list(
            config.DATA.DATA_PATH, "metadata_no_france.csv", csv_dir=csv_dir
        )
        if config.DATA.NUM_SAMPLES is not None:
            all_train_files = all_train_files[: config.DATA.NUM_SAMPLES]

        n_val = int(
            0.05 * len(all_train_files)
        )  # 5% of all patches are used for validation
        n_train = len(all_train_files) - n_val
        generator = torch.Generator().manual_seed(1234)
        train_indices, val_indices = torch.utils.data.random_split(
            range(len(all_train_files)), [n_train, n_val], generator=generator
        )

        train_files = [all_train_files[i] for i in train_indices.indices]
        val_nofrance_files = [all_train_files[i] for i in val_indices.indices]

        dataset_train = EuropeCanopyDataset(
            train_files, img_size=config.DATA.IMG_SIZE, val=False
        )
        dataset_val = EuropeCanopyDataset(
            val_nofrance_files, img_size=config.DATA.IMG_SIZE, val=True
        )
        logger.info(
            f"({config.LOCAL_RANK}/{global_rank}) Built Europe training dataset with {len(dataset_train)} patches"
        )
        logger.info(
            f"({config.LOCAL_RANK}/{global_rank}) Built Europe validation dataset (non-France) with {len(dataset_val)} patches"
        )

        sampler_train = DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        sampler_val = SubsetRandomSampler(
            np.arange(global_rank, len(dataset_val), num_tasks)
        )

        data_loader_train = DataLoader(
            dataset_train,
            sampler=sampler_train,
            batch_size=config.DATA.BATCH_SIZE,
            num_workers=config.DATA.NUM_WORKERS,
            persistent_workers=False,
            pin_memory=config.DATA.PIN_MEMORY,
            drop_last=True,
        )
        data_loader_val = DataLoader(
            dataset_val,
            sampler=sampler_val,
            batch_size=config.DATA.BATCH_SIZE,
            shuffle=False,
            num_workers=min(2, config.DATA.NUM_WORKERS),
            persistent_workers=False,
            pin_memory=False,
            drop_last=False,
        )

        logger.info(f"({config.LOCAL_RANK}/{global_rank}) Built dataloaders")

        return dataset_train, dataset_val, data_loader_train, data_loader_val

    else:
        raise NotImplementedError(
            f"Dataset '{config.DATA.DATASET}' is not supported. "
            "Use 'open-canopy' or 'europe-canopy'."
        )


def build_dataset(is_val, config: CONFIG):
    if config.DATA.DATASET == "open-canopy":
        dataset = OpenCanopyDataset(
            config.DATA.DATA_PATH,
            img_size=config.DATA.IMG_SIZE,
            val=is_val,
            include_als=True,
        )
    elif config.DATA.DATASET == "europe-canopy":
        csv_dir = os.path.join(os.path.dirname(__file__), "europe_dataset")
        files = _build_file_list(
            config.DATA.DATA_PATH, "metadata_no_france.csv", csv_dir=csv_dir
        )
        dataset = EuropeCanopyDataset(files, img_size=config.DATA.IMG_SIZE, val=is_val)
    else:
        raise NotImplementedError(
            f"Dataset '{config.DATA.DATASET}' is not supported. "
            "Use 'open-canopy' or 'europe-canopy'."
        )
    return dataset
