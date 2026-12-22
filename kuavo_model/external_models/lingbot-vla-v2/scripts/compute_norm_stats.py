import json
import numpy as np
import os
import sys
import random
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import trange, tqdm
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import torch.multiprocessing as mp
import torch
import torch.distributed as dist

from lingbotvla.data import build_vla_dataset
from lingbotvla.utils.normalize import (
    RunningStats,
    RunningStatsState,
)
from lingbotvla.models import build_processor
from lingbotvla.utils import helper
from lingbotvla.utils.arguments import parse_args
from lingbotvla.utils.dist_utils import all_reduce
import lingbotvla.utils.normalize as normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tasks.vla.train_lingbotvla import MyTrainingArguments, MyDataArguments

logger = helper.create_logger(__name__)


@dataclass
class NormComputeModelArguments:
    rtc_training_max_delay: int = field(
        default=0,
        metadata={
            "help": "Accepted for training-config compatibility; unused when computing normalization statistics."
        },
    )
    model_path: str = None
    tokenizer_path: str = None
    config_path: str = None
    post_training: bool = False
    adanorm_time: bool = False
    config_key: str = None
    moe_implementation: str = None


@dataclass
class NormComputeDataArguments(MyDataArguments):
    data_ratio_for_norm_compute: float = field(
        default=1.0,
        metadata={"help": "data ratio for norm compute."},
    )
    robot_name: str = field(
        default=None,
        metadata={"help": "robot name to compute norm."},
    )
    norm_path: str = field(
        default=None,
        metadata={"help": "Path to save norm stats."},
    )
    norm_merge_chunk_dim: bool = field(
        default=True,
        metadata={"help": "If merge chunk dim of action for norm compute."},
    )


@dataclass
class Arguments:
    model: "NormComputeModelArguments" = field(default_factory=NormComputeModelArguments)
    data: "NormComputeDataArguments" = field(default_factory=NormComputeDataArguments)
    train: "MyTrainingArguments" = field(default_factory=MyTrainingArguments)


def get_all_tasks(task_files, robot_name, sep=' '):
    task_files = task_files.split(',')
    data_names, task_list = [], []
    for task_file in task_files:
        assert task_file.lower().endswith('.txt')
        with open(task_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data_name, task = line.split(sep)
                if robot_name is not None and data_name not in robot_name:
                    continue
                data_names.append(data_name)
                task_list.append(task)
        f.close()
    return data_names, task_list


def collate_dict(batch_list):
    """
    Convert [{ 'a': t1, 'b': t2 }, { 'a': t3, 'b': t4 }]
    into { 'a': tensor([t1, t3]), 'b': tensor([t2, t4]) }
    """
    keys = batch_list[0].keys()
    batch = {}
    for key in keys:
        # If it is a Tensor, stack them together
        if isinstance(batch_list[0][key], torch.Tensor):
            batch[key] = torch.stack([item[key] for item in batch_list])
    return batch

# Worker logic - use an initializer to avoid passing the entire dataset with every task
_global_dataset = None
# fork 启动方式下，父进程在创建 Pool 前写入的配置会被 worker 直接继承
_WORKER_NORM_CFG = None

def init_worker(dataset):
    global _global_dataset
    _global_dataset = dataset

def worker_fn(indices):
    global _global_dataset
    # 1. Fetch each dict one by one
    samples = [_global_dataset[i] for i in indices]
    # 2. Collate the list of dicts into a single large dict (Batch)
    batch = collate_dict(samples)
    return batch

def worker_accumulate(task_indices):
    """处理一整块样本：在 worker 进程内部直接完成 RunningStats 累积，
    只把每个键的统计状态（纯 numpy/pydantic 数据，MB 级）回传给主进程。

    旧实现以 micro_batch_size=1 产生 18 万个任务，每个任务把 collate 后的
    整批 tensor 经 Pool 管道回传；容器内 torch 共享内存通道在这种规模下会
    触发 "received 0 items of ancdata"（fd 策略）或 /dev/shm 文件/VMA 风暴
    导致的 mmap ENOMEM 与管道堵塞，最终结果线程崩溃或主循环永久假死。
    改成块内聚合后，任务数降到约 180，且回传载荷不含任何 torch tensor。
    """
    global _global_dataset, _WORKER_NORM_CFG
    cfg = _WORKER_NORM_CFG
    state_keys = cfg["state_keys"]
    action_keys = cfg["action_keys"]
    delta_norm = cfg["delta_norm"]
    norm_merge_chunk_dim = cfg["norm_merge_chunk_dim"]
    micro_batch_size = max(int(cfg["micro_batch_size"]), 1)

    stats = {key: RunningStats() for key in action_keys + state_keys}

    for start in range(0, len(task_indices), micro_batch_size):
        batch_indices = task_indices[start:start + micro_batch_size]
        batch = worker_fn(batch_indices)
        # 与原主循环完全一致的逐键累积逻辑
        for key in state_keys:
            values = np.asarray(batch[key])
            stats[key].update(values.reshape(-1, values.shape[-1]))
        for key in action_keys:
            if delta_norm[key] and not norm_merge_chunk_dim:
                values = np.asarray(batch[key].reshape(batch[key].shape[0], -1))
            else:
                values = np.asarray(batch[key])
            stats[key].update(values.reshape(-1, values.shape[-1]))

    states = {key: stats[key].get_state().model_dump() for key in stats}
    return len(task_indices), states

def get_batch_indices(target_ids, batch_size):
    return [target_ids[i:i + batch_size] for i in range(0, len(target_ids), batch_size)]


def compute_norm(dataset, batch_size, stats, state_norm_keys, acton_norm_keys, delta_norm, ratio,
                 rank=0, world_size=1, num_workers=8, norm_merge_chunk_dim=False):
    if ratio < 1:
        num_step = int(len(dataset)*ratio)
        # Fix the seed so every rank samples the same global subset; slicing it
        # afterwards yields a deterministic, disjoint partition.
        random.seed(42)
        data_ids = random.sample(range(len(dataset)), num_step)
    else:
        data_ids = list(range(len(dataset)))

    # Strided slicing by rank offsets the imbalance caused by differing sub-dataset sizes.
    data_ids = data_ids[rank::world_size]

    mp.set_start_method('fork', force=True)

    # 每个 worker 任务处理一整块样本（默认 1024 帧），并在 worker 内部完成
    # RunningStats 累积；任务数从 ~18 万降到 ~180，回传的只是统计状态。
    # 可用环境变量 NORM_SAMPLES_PER_TASK 调整块大小。
    samples_per_task = max(int(os.environ.get("NORM_SAMPLES_PER_TASK", "1024")), int(batch_size))
    all_task_indices = get_batch_indices(data_ids, samples_per_task)

    global _WORKER_NORM_CFG
    _WORKER_NORM_CFG = dict(
        state_keys=list(state_norm_keys),
        action_keys=list(acton_norm_keys),
        delta_norm=delta_norm,
        norm_merge_chunk_dim=norm_merge_chunk_dim,
        micro_batch_size=batch_size,
    )

    shard_states = []
    # With the initializer each worker initializes the dataset only once, avoiding
    # passing it along with every task.
    with mp.Pool(processes=num_workers, initializer=init_worker, initargs=(dataset,)) as pool:
        # imap_unordered returns results as soon as they are ready without preserving
        # order, which is the most efficient. Only indices are passed now, not the
        # whole dataset.
        results_generator = pool.imap_unordered(worker_accumulate, all_task_indices)

        with tqdm(
            total=len(data_ids),
            unit="frame",
            ncols=100,
            disable=(rank != 0),
            desc=f"rank{rank}",
        ) as pbar:
            for n_frames, states in results_generator:
                shard_states.append(states)
                pbar.update(n_frames)

    # 各 worker 分块互不相交，这里使用与多 rank 汇总完全相同的 RunningStats.merge
    # 一次性合并；不要逐块增量 merge，否则直方图会被反复 rebin 而扩散。
    for key in stats.keys():
        objs = [
            RunningStats.from_state(RunningStatsState(**shard[key]))
            for shard in shard_states
            if shard.get(key) is not None
        ]
        if not objs:
            raise RuntimeError(f"No worker produced stats for key={key!r}")
        stats[key] = RunningStats.merge(objs)

    del pool
    del dataset

def get_norm_stats(stats, delta_norm, chunk_size, norm_merge_chunk_dim=False):
    assert stats is not None
    norm_stats = {}
    for key, state in stats.items():
        _chunk_size = chunk_size if (key in delta_norm and delta_norm[key]==True) and not norm_merge_chunk_dim else None
        norm_stats[key] = state.get_statistics(chunk_size=_chunk_size)
    return norm_stats


def _init_dataset_worker(
    args, data_names
) -> 'LeRobotDataset':
    
    args.data.chunk_size = args.train.chunk_size
    dataset = build_vla_dataset(dataset_config=args.data, 
                                model_config=None, 
                                config=None, 
                                processor=None, 
                                do_nomalize = False,
                                return_item = True,
                                disabled_image_features = True)
    
    return dataset

if __name__ == "__main__":

    args = parse_args(Arguments)
    if args.data.norm_path is None:
        args.data.norm_path = args.data.norm_stats_file

    # Distributed initialization: reuse train.sh + torchrun; RANK/WORLD_SIZE/LOCAL_RANK are already injected via env vars
    if args.train.world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(f"cuda:{args.train.local_rank}")
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    rank = args.train.global_rank
    world_size = args.train.world_size

    logger.info(f"Process rank: {rank}, world size: {world_size}")
    logger.info_rank0(json.dumps(asdict(args), indent=2))

    logger.info_rank0("Prepare data")
    stats = None

    assert args.data.datasets_type == 'vla'

    robot_name = args.data.robot_name.split(',') if args.data.robot_name is not None else None
    
    if args.data.data_name == 'multi':
        data_names, repo_ids = get_all_tasks(args.data.train_path, robot_name)
        if robot_name is None:
            assert len(set(data_names)) == 1
        else:
            for data_name in set(data_names):
                assert data_name in robot_name
    else:
        data_names, repo_ids = [args.data.data_name], [args.data.train_path]
        args.data.data_name = 'multi'


    filename = '_'.join(list(set(data_names)))
    tmp_dir = f"tmp/"
    if rank == 0:
        os.makedirs(tmp_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    filename = os.path.join(tmp_dir, f"tmp_{filename}_rank{rank}.txt")
    with open(filename, 'w') as f:
        for robot, task in zip(data_names, repo_ids):
            f.write(f"{robot} {task}\n")
    f.close()
    args.data.train_path = filename
    dataset = _init_dataset_worker(args, data_names)
    if rank == 0:
        print(f"===========\nProcessing {len(dataset._datasets)} lerobot datasets\n===========")
    os.remove(filename)
    assert len(list(set([' '.join(_datasets.state_features+_datasets.action_features) for _datasets in dataset._datasets])))==1

    state_norm_keys = dataset._datasets[0].state_features
    acton_norm_keys = dataset._datasets[0].action_features
    delta_norm = dataset._datasets[0].feature_transform.action_subtract_state
    stats = {key: normalize.RunningStats() for key in acton_norm_keys+state_norm_keys}
    chunk_size = args.data.chunk_size
    
    ratio = args.data.data_ratio_for_norm_compute
    compute_norm(dataset, args.train.micro_batch_size, stats, state_norm_keys, acton_norm_keys,
                 delta_norm, ratio=ratio, rank=rank, world_size=world_size,
                 num_workers=args.data.num_workers, norm_merge_chunk_dim=args.data.norm_merge_chunk_dim)

    # Cross-rank merge: each rank serializes its local stats and all_gather_object's
    # them to all ranks; rank0 performs the actual merge and persists the result.
    if world_size > 1:
        local_state = {
            k: (v.get_state().model_dump() if v._count > 0 else None)
            for k, v in stats.items()
        }
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_state)
        if rank == 0:
            merged = {}
            for key in stats.keys():
                objs = []
                for shard in gathered:
                    if shard is None or shard.get(key) is None:
                        continue
                    objs.append(RunningStats.from_state(RunningStatsState(**shard[key])))
                if not objs:
                    raise RuntimeError(f"No rank produced any data for key={key!r}")
                merged[key] = RunningStats.merge(objs)
            stats = merged
        dist.barrier()

    if rank == 0:
        norm_stats = get_norm_stats(stats, delta_norm, chunk_size, args.data.norm_merge_chunk_dim)
        output_path = Path(args.data.norm_path)
        print(f"Writing stats to: {output_path}")
        normalize.save(output_path, norm_stats, stats[state_norm_keys[0]]._count)

    if world_size > 1:
        dist.destroy_process_group()
