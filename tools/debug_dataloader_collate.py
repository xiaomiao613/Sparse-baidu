#!/usr/bin/env python3
"""
Debug script for DataLoader collate failures (e.g. "Trying to resize storage that is not resizable").

Goal:
  - Reproduce the failure quickly without running model forward/backward.
  - Print which key (and nested level) has inconsistent shapes/dtypes across the batch.
  - Print dataset indices / fragment / timestamp to locate the bad sample.

Usage (example):
  /root/miniforge3/envs/sam_adapter/bin/python tools/debug_dataloader_collate.py \
    projects/configs/sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py \
    --world-size 4 --rank -1 --num-workers 12 --max-iters 2000 --seed 0
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import traceback
from functools import partial
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _ensure_repo_root_on_syspath() -> None:
    # When running as `python tools/xxx.py`, sys.path[0] is `tools/`,
    # which doesn't contain the `projects/` namespace package.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _import_plugin_if_needed(cfg, config_path: str) -> None:
    """Mirror tools/train.py plugin import behavior to register custom modules."""
    if not getattr(cfg, "plugin", False):
        return

    plugin_dir = getattr(cfg, "plugin_dir", None)
    if plugin_dir:
        module_dir = os.path.dirname(plugin_dir)
    else:
        module_dir = os.path.dirname(config_path)

    module_dir_parts = module_dir.split("/")
    module_path = module_dir_parts[0]
    for part in module_dir_parts[1:]:
        module_path = module_path + "." + part

    print(f"[debug] import plugin module: {module_path}", flush=True)
    importlib.import_module(module_path)


def _describe_value(v: Any) -> str:
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None  # type: ignore

    try:
        import torch
    except Exception:  # pragma: no cover
        torch = None  # type: ignore

    try:
        from mmcv.parallel import DataContainer
    except Exception:  # pragma: no cover
        DataContainer = None  # type: ignore

    if DataContainer is not None and isinstance(v, DataContainer):
        data = getattr(v, "data", None)
        return (
            f"DataContainer(cpu_only={getattr(v, 'cpu_only', None)}, "
            f"stack={getattr(v, 'stack', None)}, "
            f"pad_dims={getattr(v, 'pad_dims', None)}, "
            f"data_type={type(data).__name__})"
        )

    if torch is not None and torch.is_tensor(v):
        return f"torch.Tensor(dtype={v.dtype}, shape={tuple(v.shape)}, device={v.device})"

    if np is not None and isinstance(v, np.ndarray):
        return (
            f"np.ndarray(dtype={v.dtype}, shape={v.shape}, "
            f"C={v.flags.get('C_CONTIGUOUS', None)}, "
            f"OWNDATA={v.flags.get('OWNDATA', None)})"
        )

    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__}(len={len(v)})"

    # Keep scalars short
    if isinstance(v, (int, float, str, bool)) or v is None:
        return f"{type(v).__name__}({v})"

    return type(v).__name__


def _print_batch_debug_meta(batch: Sequence[Dict[str, Any]]) -> None:
    for i, sample in enumerate(batch):
        meta = None
        try:
            img_metas = sample.get("img_metas")
            meta = getattr(img_metas, "data", None)
        except Exception:
            meta = None

        if isinstance(meta, dict):
            show_keys = [
                "debug_dataset_idx",
                "debug_fragment_name",
                "debug_processed_timestamp",
                "timestamp",
            ]
            meta_show = {k: meta.get(k) for k in show_keys if k in meta}
        else:
            meta_show = {}

        print(f"[debug] sample[{i}] meta={meta_show}", flush=True)


def _find_first_failed_key(
    batch: Sequence[Dict[str, Any]], samples_per_gpu: int
) -> Tuple[Optional[str], Optional[Exception]]:
    from mmcv.parallel import collate as mmcv_collate

    keys: List[str] = sorted({k for d in batch for k in d.keys()})
    for key in keys:
        values = [d.get(key) for d in batch]
        try:
            mmcv_collate(values, samples_per_gpu=samples_per_gpu)
        except Exception as e:
            return key, e
    return None, None


def _print_failed_key_details(
    key: str, batch: Sequence[Dict[str, Any]], samples_per_gpu: int
) -> None:
    values = [d.get(key) for d in batch]
    print(f"[debug] collate failing key: {key}", flush=True)
    for i, v in enumerate(values):
        print(f"[debug]   {key}[{i}]: {_describe_value(v)}", flush=True)
        if isinstance(v, (list, tuple)):
            for j, vv in enumerate(v):
                print(
                    f"[debug]     {key}[{i}][{j}]: {_describe_value(vv)}",
                    flush=True,
                )

    # Extra: common nested list case (e.g. gt_depth)
    if all(isinstance(v, (list, tuple)) for v in values):
        max_len = max(len(v) for v in values) if values else 0
        for j in range(max_len):
            shapes = []
            for v in values:
                if j >= len(v):
                    shapes.append(None)
                else:
                    shapes.append(_describe_value(v[j]))
            print(f"[debug]   {key} level[{j}] items={shapes}", flush=True)

    # Try to collate deeper to expose nested mismatch location.
    try:
        from mmcv.parallel import collate as mmcv_collate

        mmcv_collate(values, samples_per_gpu=samples_per_gpu)
    except Exception:
        traceback.print_exc()


def debug_collate(batch: Sequence[Dict[str, Any]], samples_per_gpu: int = 1):
    """A wrapper around mmcv.collate that prints the exact failing key."""
    from mmcv.parallel import collate as mmcv_collate

    try:
        return mmcv_collate(batch, samples_per_gpu=samples_per_gpu)
    except Exception as e:
        print("\n" + "=" * 90, flush=True)
        print("[debug] DataLoader collate failed", flush=True)
        print(f"[debug] error: {type(e).__name__}: {e}", flush=True)
        _print_batch_debug_meta(batch)

        key, key_err = _find_first_failed_key(batch, samples_per_gpu)
        if key is not None:
            print(
                f"[debug] first failing key={key}, err={type(key_err).__name__}: {key_err}",
                flush=True,
            )
            _print_failed_key_details(key, batch, samples_per_gpu)
        else:
            print("[debug] could not isolate failing key by per-key collate", flush=True)

        print("=" * 90 + "\n", flush=True)
        raise


class DebugDatasetWrapper:
    """Wrap a dataset to inject debug meta (index/fragment/timestamp) into img_metas."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name: str):
        # Delegate attributes (e.g. flag / keep_consistent_seq_aug / get_augmentation)
        return getattr(self.dataset, name)

    def __getitem__(self, idx):
        raw_idx = None
        try:
            if isinstance(idx, dict) and "idx" in idx:
                raw_idx = int(idx["idx"])
            else:
                raw_idx = int(idx)
        except Exception:
            raw_idx = None

        sample = self.dataset[idx]

        # Inject debug info into img_metas (cpu_only) so it survives collate.
        try:
            img_metas = sample.get("img_metas")
            meta = getattr(img_metas, "data", None)
            if isinstance(meta, dict) and raw_idx is not None:
                meta["debug_dataset_idx"] = raw_idx
                if hasattr(self.dataset, "data_infos"):
                    info = self.dataset.data_infos[raw_idx]
                    if isinstance(info, dict):
                        meta["debug_fragment_name"] = info.get("fragment_name")
                        meta["debug_processed_timestamp"] = info.get(
                            "processed_timestamp"
                        )
        except Exception:
            pass

        return sample


def build_debug_dataloader(
    cfg,
    dataset,
    *,
    samples_per_gpu: int,
    num_workers: int,
    world_size: int,
    rank: int,
    seed: int,
    prefetch_factor: Optional[int] = None,
    persistent_workers: bool = False,
):
    import numpy as np
    from torch.utils.data import DataLoader

    from projects.mmdet3d_plugin.datasets.samplers.group_in_batch_sampler import (
        GroupInBatchSampler,
    )

    # Ensure deterministic sampler-side numpy usage.
    np.random.seed(seed)

    batch_sampler = GroupInBatchSampler(
        dataset,
        batch_size=samples_per_gpu,
        world_size=world_size,
        rank=rank,
        seed=seed,
    )

    kwargs = dict(
        batch_size=1,  # unused when batch_sampler is provided
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        collate_fn=partial(debug_collate, samples_per_gpu=samples_per_gpu),
        pin_memory=False,
        persistent_workers=bool(persistent_workers) if num_workers > 0 else False,
    )
    if prefetch_factor is not None and num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)

    return DataLoader(dataset, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug DataLoader collate failures for BaiduGT/Sparse4D training."
    )
    parser.add_argument("config", help="config path (e.g. projects/configs/*.py)")
    parser.add_argument("--max-iters", type=int, default=2000, help="max iters to run")
    parser.add_argument("--print-every", type=int, default=50, help="print progress every N iters")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="override DataLoader num_workers (default from cfg.data.workers_per_gpu)",
    )
    parser.add_argument(
        "--samples-per-gpu",
        type=int,
        default=None,
        help="override samples_per_gpu (default from cfg.data.samples_per_gpu)",
    )
    parser.add_argument("--seed", type=int, default=None, help="random seed (default 0)")
    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="simulate DDP world_size for GroupInBatchSampler",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=0,
        help="simulate DDP rank for GroupInBatchSampler; use -1 to run all ranks sequentially",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=None,
        help="DataLoader prefetch_factor (only valid when num_workers>0)",
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="DataLoader persistent_workers (only valid when num_workers>0)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _ensure_repo_root_on_syspath()

    # Use fork like tools/train.py to match behavior (Linux only).
    try:
        import torch.multiprocessing as mp

        mp.set_start_method("fork", force=True)
    except Exception:
        pass

    from mmcv import Config

    cfg = Config.fromfile(args.config)
    _import_plugin_if_needed(cfg, args.config)

    seed = 0 if args.seed is None else int(args.seed)
    try:
        from mmdet.apis import set_random_seed

        set_random_seed(seed, deterministic=False)
    except Exception:
        # still set numpy/python in our own scope
        import random
        import numpy as np

        random.seed(seed)
        np.random.seed(seed)

    from mmdet.datasets import build_dataset

    train_cfg = cfg.data.train
    dataset = build_dataset(train_cfg)
    dataset = DebugDatasetWrapper(dataset)

    samples_per_gpu = (
        int(args.samples_per_gpu)
        if args.samples_per_gpu is not None
        else int(cfg.data.get("samples_per_gpu", 1))
    )
    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(cfg.data.get("workers_per_gpu", 0))
    )

    ranks: Iterable[int]
    if args.rank == -1:
        ranks = range(int(args.world_size))
    else:
        ranks = [int(args.rank)]

    for rank in ranks:
        print(
            f"\n[debug] start dataloader: world_size={args.world_size}, rank={rank}, "
            f"samples_per_gpu={samples_per_gpu}, num_workers={num_workers}, seed={seed}\n",
            flush=True,
        )
        loader = build_debug_dataloader(
            cfg,
            dataset,
            samples_per_gpu=samples_per_gpu,
            num_workers=num_workers,
            world_size=int(args.world_size),
            rank=int(rank),
            seed=seed,
            prefetch_factor=args.prefetch_factor,
            persistent_workers=args.persistent_workers,
        )

        it = iter(loader)
        for i in range(int(args.max_iters)):
            if i % int(args.print_every) == 0:
                print(f"[debug] rank={rank} iter={i} ...", flush=True)
            try:
                next(it)
            except Exception as e:
                print(
                    f"[debug] rank={rank} failed at iter={i}: {type(e).__name__}: {e}",
                    flush=True,
                )
                # Surface the full traceback
                traceback.print_exc()
                return 2

    print("[debug] finished without collate failure within max_iters", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
