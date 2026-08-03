# Usage: python3 tools/get_model_flops.py --config projects/configs/sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py --checkpoint /defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl/iter_544530.pth --device cuda:0 --temporal-warmup 1  # warmup=1统计稳定态(含时序投影)，warmup=0统计第一帧(不含时序投影)
import os
import sys
import argparse
import warnings


# Ensure repo root is on PYTHONPATH when running as a script:
# `python tools/get_model_flops.py ...` sets sys.path[0] to `tools/`, so `import projects` would fail.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute Sparse4D FLOPs/Params (mmcv flops_counter + manual deformable agg FLOPs)."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Config file path, e.g. projects/configs/xxx.py",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional checkpoint path (.pth). If omitted, only config-initialized weights are used.",
    )
    parser.add_argument("--device", default="cuda:0", help="e.g. cuda:0 or cpu")
    parser.add_argument(
        "--modules",
        default="total,img_backbone,img_neck,head",
        help="Comma-separated list: total,img_backbone,img_neck,head",
    )
    parser.add_argument(
        "--no-deformable-agg-flops",
        action="store_true",
        help="Do not add manual FLOPs for DeformableFeatureAggregationDist.",
    )
    parser.add_argument(
        "--temporal-warmup",
        type=int,
        default=0,
        help=(
            "Run N warmup forwards before counting FLOPs (fills InstanceBank temporal cache). "
            "FLOPs are measured on the (N+1)-th forward; useful for temporal/InstanceBank models."
        ),
    )
    parser.add_argument(
        "--temporal-delta",
        type=float,
        default=None,
        help=(
            "Optional timestamp delta added per warmup step. If omitted, uses "
            "model.head.instance_bank.default_time_interval when available."
        ),
    )
    parser.add_argument(
        "--no-reset-instance-bank",
        action="store_true",
        help=(
            "Do not reset model.head.instance_bank before each module measurement. "
            "By default we reset it to keep 'total/img_backbone/img_neck/head' results comparable."
        ),
    )
    return parser.parse_args()


def _safe_load_checkpoint(model, checkpoint_path: str):
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    model_state = model.state_dict()
    matched = {k: v for k, v in state_dict.items() if k in model_state and v.shape == model_state[k].shape}
    model.load_state_dict(matched, strict=False)


def _maybe_reset_instance_bank(model):
    head = getattr(model, "head", None)
    instance_bank = getattr(head, "instance_bank", None) if head is not None else None
    if instance_bank is not None and hasattr(instance_bank, "reset"):
        instance_bank.reset()


def _increment_timestamp_in_metas(metas, delta):
    if metas is None or "timestamp" not in metas:
        return
    ts = metas["timestamp"]
    try:
        import torch

        if torch.is_tensor(ts):
            metas["timestamp"] = ts + ts.new_tensor(delta)
            return
    except Exception:
        pass
    try:
        metas["timestamp"] = ts + delta
    except Exception:
        return


def _estimate_instance_bank_temporal_projection_flops(model, batch_size: int) -> int:
    """
    Estimate FLOPs of InstanceBank temporal anchor projection (not counted by mmcv flops_counter).
    This counts raw tensor ops inside SparseBox3DKeyPointsGenerator.anchor_projection.
    """
    head = getattr(model, "head", None)
    instance_bank = getattr(head, "instance_bank", None) if head is not None else None
    if instance_bank is None:
        return 0
    if getattr(instance_bank, "num_temp_instances", 0) <= 0:
        return 0
    anchor_handler = getattr(instance_bank, "anchor_handler", None)
    if anchor_handler is None or not hasattr(anchor_handler, "anchor_projection"):
        return 0

    try:
        from projects.mmdet3d_plugin.core.box3d import VX
    except Exception:
        VX = 8

    try:
        anchor_dim = int(instance_bank.anchor.shape[-1])
    except Exception:
        anchor_dim = 11
    vel_dim = max(0, anchor_dim - int(VX))
    num_temp = int(instance_bank.num_temp_instances)

    # Per-anchor FLOPs (mul/add/div each count as 1 FLOP).
    per_anchor_mul = vel_dim + 9 + 4 + (vel_dim * vel_dim)
    per_anchor_add = 3 + 6 + 3 + 2 + (vel_dim * max(vel_dim - 1, 0))

    velocity_mode = getattr(instance_bank, "velocity_mode", "absolute")
    per_batch_extra = 0
    if velocity_mode == "relative":
        # ego_vel estimation in _ego_velocity_from_T:
        # R^T @ t: 3x3 matmul -> 9 mul + 6 add; divide by dt -> 3 div
        per_batch_extra += 9 + 6 + 3
        # vel + ego_vel broadcast add: vel_dim add per anchor
        per_anchor_add += vel_dim

    total = batch_size * (per_batch_extra + num_temp * (per_anchor_mul + per_anchor_add))
    return int(total)


def main():
    warnings.filterwarnings("ignore")

    args = parse_args()

    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.cnn.utils.flops_counter import add_flops_counting_methods
    from mmcv.parallel import scatter
    from mmdet.datasets import build_dataset
    from mmdet.models import build_detector

    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    cfg = Config.fromfile(args.config)

    dataset = build_dataset(cfg.data.val)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
    )
    data = next(iter(dataloader))

    device = torch.device(args.device)
    if device.type == "cuda":
        data = scatter(data, [device.index])[0]

    model = build_detector(cfg.model)
    model = model.to(device)
    if args.checkpoint:
        _safe_load_checkpoint(model, args.checkpoint)
    model = model.eval()

    deformable_agg_flops = 0
    if not args.no_deformable_agg_flops:
        try:
            num_key_pts = (
                cfg.model["head"]["deformable_model"]["kps_generator"]["num_learnable_pts"]
                + len(cfg.model["head"]["deformable_model"]["kps_generator"]["fix_scale"])
            )
            bilinear_flops = 11
            deformable_agg_flops = (
                cfg.num_decoder
                * cfg.embed_dims
                * cfg.num_levels
                * cfg.model["head"]["instance_bank"]["num_anchor"]
                * cfg.model["head"]["deformable_model"]["num_cams"]
                * num_key_pts
                * bilinear_flops
            )
        except Exception:
            deformable_agg_flops = 0

    modules = [m.strip() for m in args.modules.split(",") if m.strip()]
    total_flops = None
    total_params = None

    for module in modules:
        if not args.no_reset_instance_bank:
            _maybe_reset_instance_bank(model)

        flops_model = add_flops_counting_methods(getattr(model, module) if module != "total" else model)
        flops_model.eval()

        warmup_steps = max(int(args.temporal_warmup), 0)
        if warmup_steps > 0:
            try:
                delta = (
                    float(args.temporal_delta)
                    if args.temporal_delta is not None
                    else float(getattr(getattr(getattr(model, "head", None), "instance_bank", None), "default_time_interval", 0.5))
                )
            except Exception:
                delta = 0.5

            with torch.no_grad():
                for _ in range(warmup_steps):
                    if module == "img_backbone":
                        flops_model(data["img"].flatten(0, 1))
                    elif module == "img_neck":
                        flops_model(model.img_backbone(data["img"].flatten(0, 1)))
                    elif module == "head":
                        flops_model(model.extract_feat(data["img"], metas=data), data)
                    else:
                        flops_model(**data)
                    _increment_timestamp_in_metas(data, delta)

        flops_model.start_flops_count()

        if module == "img_backbone":
            flops_model(data["img"].flatten(0, 1))
        elif module == "img_neck":
            flops_model(model.img_backbone(data["img"].flatten(0, 1)))
        elif module == "head":
            flops_model(model.extract_feat(data["img"], metas=data), data)
        else:
            flops_model(**data)

        flops_count, params_count = flops_model.compute_average_flops_cost()
        flops_count *= flops_model.__batch_counter__
        flops_model.stop_flops_count()

        if deformable_agg_flops and module in {"head", "total"}:
            flops_count += deformable_agg_flops

        if warmup_steps > 0 and module in {"head", "total"}:
            flops_count += _estimate_instance_bank_temporal_projection_flops(model, batch_size=1)

        if module == "total":
            total_flops = flops_count
            total_params = params_count

        if total_flops and total_params:
            flops_pct = flops_count / total_flops * 100
            params_pct = params_count / total_params * 100
        else:
            flops_pct = 0.0
            params_pct = 0.0

        print(
            f"{module:<13} complexity: "
            f"FLOPs={flops_count / 1e9:>8.4f} G / {flops_pct:>6.2f}%, "
            f"Params={params_count / 1e6:>8.4f} M / {params_pct:>6.2f}%."
        )


if __name__ == "__main__":
    main()
