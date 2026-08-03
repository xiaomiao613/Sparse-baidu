from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _parse_args():
    p = argparse.ArgumentParser(description="Export Sparse4D (version2) to segmented ONNX for 7V temporal deployment.")
    p.add_argument(
        "--config",
        required=True,
        help="Config path, e.g. projects/configs/xxx.py",
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint path (.pth).",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for ONNX files.",
    )
    p.add_argument("--opset", type=int, default=16)
    p.add_argument("--num-cams", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--input-h", type=int, default=None)
    p.add_argument("--input-w", type=int, default=None)
    p.add_argument(
        "--export",
        default="backbone,head_first,head_next",
        help="Comma-separated: backbone,head_first,head_next",
    )
    p.add_argument(
        "--device",
        default="cuda:0",
        help="cuda:0 or cpu",
    )
    p.add_argument(
        "--validate-ort",
        action="store_true",
        help="Try to load exported ONNX with onnxruntime (no onnx/onnxsim dependency).",
    )
    return p.parse_args()


def _override_cfg_for_export(cfg, num_cams: int):
    # Critical: export needs feature_maps list (not feature_maps_format output).
    cfg.model["use_deformable_func"] = False
    cfg.model["img_backbone"]["with_cp"] = False
    cfg.model["head"]["deformable_model"]["use_deformable_func"] = False

    # 7V support while keeping base cfg as 6V:
    cfg.model["head"]["deformable_model"]["num_cams"] = int(num_cams)


def _load_model(cfg, checkpoint_path: str, device):
    import torch
    from mmdet.models import build_detector
    from mmcv.runner import load_checkpoint

    model = build_detector(cfg.model)
    model.to(device)
    load_checkpoint(model, checkpoint_path, map_location="cpu", strict=False)
    model.eval()
    return model


def _dummy_inputs(bs: int, num_cams: int, h: int, w: int, device, dtype):
    import torch

    img = torch.randn(bs, num_cams, 3, h, w, device=device, dtype=dtype)

    # Meta tensors for Dist deformable + camera embed
    projection_mat = torch.randn(bs, num_cams, 4, 4, device=device, dtype=dtype)
    lidar2cam = torch.randn(bs, num_cams, 4, 4, device=device, dtype=dtype)
    cam_intrinsic = torch.randn(bs, num_cams, 3, 3, device=device, dtype=dtype)
    cam_distortion = torch.randn(bs, num_cams, 8, device=device, dtype=dtype)
    image_wh = torch.tensor([w, h], device=device, dtype=dtype).view(1, 1, 2).repeat(bs, num_cams, 1)

    # Temporal tensors
    prev_timestamp = torch.zeros(bs, device=device, dtype=dtype)
    cur_timestamp = torch.ones(bs, device=device, dtype=dtype) * 0.5
    T_prev2cur = torch.eye(4, device=device, dtype=dtype).view(1, 4, 4).repeat(bs, 1, 1)

    return dict(
        img=img,
        projection_mat=projection_mat,
        lidar2cam=lidar2cam,
        cam_intrinsic=cam_intrinsic,
        cam_distortion=cam_distortion,
        image_wh=image_wh,
        prev_timestamp=prev_timestamp,
        cur_timestamp=cur_timestamp,
        T_prev2cur=T_prev2cur,
    )


def main():
    args = _parse_args()
    exports = [x.strip() for x in args.export.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from mmcv import Config

    cfg = Config.fromfile(args.config)
    # Ensure plugin modules are imported so custom registries (Sparse4D*, etc.) are available.
    # This repo's configs often use `plugin=True` + `plugin_dir="projects/mmdet3d_plugin/"`.
    if cfg.get("plugin", False):
        plugin_dir = cfg.get("plugin_dir", None)
        if plugin_dir:
            abs_plugin_dir = os.path.join(_REPO_ROOT, plugin_dir)
            if abs_plugin_dir not in sys.path:
                sys.path.insert(0, abs_plugin_dir)
        # Import registers datasets/models into MMCV/MMDet registries.
        import projects.mmdet3d_plugin  # noqa: F401

    _override_cfg_for_export(cfg, args.num_cams)

    # infer input size from cfg if not provided
    input_h = args.input_h if args.input_h is not None else int(cfg.get("input_size", (352, 704))[0])
    input_w = args.input_w if args.input_w is not None else int(cfg.get("input_size", (352, 704))[1])

    device = torch.device(args.device)
    model = _load_model(cfg, args.checkpoint, device)

    from tools.deployment.backbone_wrapper import Sparse4DBackbone
    from tools.deployment.head_wrapper_dist import Sparse4DHeadFirstDist, Sparse4DHeadNextDist

    dtype = torch.float32
    dummy = _dummy_inputs(args.batch_size, args.num_cams, input_h, input_w, device=device, dtype=dtype)

    # State tensors (explicit IO contract)
    num_anchor = int(model.head.instance_bank.num_anchor)
    num_temp = int(model.head.instance_bank.num_temp_instances)
    embed_dims = int(model.head.instance_bank.embed_dims)
    anchor_dims = int(model.head.instance_bank.anchor.shape[-1])

    instance_feature = model.head.instance_bank.instance_feature.detach().to(device=device, dtype=dtype)
    anchor = model.head.instance_bank.anchor.detach().to(device=device, dtype=dtype)
    instance_feature = instance_feature[None].repeat(args.batch_size, 1, 1)
    anchor = anchor[None].repeat(args.batch_size, 1, 1)

    prev_cached_feature = torch.zeros(args.batch_size, num_temp, embed_dims, device=device, dtype=dtype)
    prev_cached_anchor = torch.zeros(args.batch_size, num_temp, anchor_dims, device=device, dtype=dtype)

    time_interval = torch.full(
        (args.batch_size,),
        float(model.head.instance_bank.default_time_interval),
        device=device,
        dtype=dtype,
    )

    # Persist init state so runtime inference/visualization can't accidentally use a mismatched checkpoint.
    # This is especially important because base_anchor/base_instance_feature are explicit ONNX inputs.
    try:
        import numpy as np

        score_thr = getattr(model.head.decoder, "score_threshold", 0.0)
        if score_thr is None:
            score_thr = 0.0

        init_state_path = out_dir / "init_state.npz"
        np.savez(
            str(init_state_path),
            base_instance_feature=instance_feature[:1].detach().cpu().numpy().astype(np.float32),
            base_anchor=anchor[:1].detach().cpu().numpy().astype(np.float32),
            num_anchor=np.array([num_anchor], dtype=np.int64),
            num_temp=np.array([num_temp], dtype=np.int64),
            embed_dims=np.array([embed_dims], dtype=np.int64),
            anchor_dims=np.array([anchor_dims], dtype=np.int64),
            default_time_interval=np.array([float(model.head.instance_bank.default_time_interval)], dtype=np.float32),
            max_time_interval=np.array([float(model.head.instance_bank.max_time_interval)], dtype=np.float32),
            decoder_score_threshold=np.array([float(score_thr)], dtype=np.float32),
        )

        meta_path = out_dir / "export_meta.json"
        meta = dict(
            config=os.path.abspath(args.config),
            checkpoint=os.path.abspath(args.checkpoint),
            opset=int(args.opset),
            num_cams=int(args.num_cams),
            batch_size=int(args.batch_size),
            input_h=int(input_h),
            input_w=int(input_w),
            num_anchor=int(num_anchor),
            num_temp=int(num_temp),
            embed_dims=int(embed_dims),
            anchor_dims=int(anchor_dims),
            default_time_interval=float(model.head.instance_bank.default_time_interval),
            max_time_interval=float(model.head.instance_bank.max_time_interval),
            decoder_score_threshold=float(score_thr),
        )
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Wrote init state: {init_state_path}")
        print(f"[OK] Wrote meta: {meta_path}")
    except Exception as e:
        print(f"[WARN] Failed to write init_state.npz/export_meta.json: {e}")

    if "backbone" in exports:
        backbone = Sparse4DBackbone(model).to(device)
        backbone_path = out_dir / "backbone.onnx"
        torch.onnx.export(
            backbone,
            (dummy["img"],),
            str(backbone_path),
            input_names=["img"],
            output_names=["feat1", "feat2", "feat3", "feat4"],
            opset_version=args.opset,
            do_constant_folding=True,
            verbose=False,
        )
        print(f"[OK] Exported: {backbone_path}")

    # Prepare backbone feats once for head exports (keeps export graphs smaller)
    with torch.no_grad():
        feats = model.extract_feat(dummy["img"], metas=None)
        feat1, feat2, feat3, feat4 = feats

    if "head_first" in exports:
        head_first = Sparse4DHeadFirstDist(model).to(device)
        head_first_path = out_dir / "head_first.onnx"
        torch.onnx.export(
            head_first,
            (
                feat1,
                feat2,
                feat3,
                feat4,
                instance_feature,
                anchor,
                time_interval,
                dummy["projection_mat"],
                dummy["lidar2cam"],
                dummy["cam_intrinsic"],
                dummy["cam_distortion"],
                dummy["image_wh"],
            ),
            str(head_first_path),
            input_names=[
                "feat1",
                "feat2",
                "feat3",
                "feat4",
                "instance_feature",
                "anchor",
                "time_interval",
                "projection_mat",
                "lidar2cam",
                "cam_intrinsic",
                "cam_distortion",
                "image_wh",
            ],
            output_names=[
                "next_instance_feature",
                "next_anchor",
                "cls",
                "quality",
            ],
            opset_version=args.opset,
            do_constant_folding=True,
            verbose=False,
        )
        print(f"[OK] Exported: {head_first_path}")

    if "head_next" in exports:
        head_next = Sparse4DHeadNextDist(model).to(device)
        head_next_path = out_dir / "head_next.onnx"
        torch.onnx.export(
            head_next,
            (
                feat1,
                feat2,
                feat3,
                feat4,
                instance_feature,
                anchor,
                prev_cached_feature,
                prev_cached_anchor,
                dummy["prev_timestamp"],
                dummy["cur_timestamp"],
                dummy["T_prev2cur"],
                dummy["projection_mat"],
                dummy["lidar2cam"],
                dummy["cam_intrinsic"],
                dummy["cam_distortion"],
                dummy["image_wh"],
            ),
            str(head_next_path),
            input_names=[
                "feat1",
                "feat2",
                "feat3",
                "feat4",
                "instance_feature",
                "anchor",
                "prev_cached_feature",
                "prev_cached_anchor",
                "prev_timestamp",
                "cur_timestamp",
                "T_prev2cur",
                "projection_mat",
                "lidar2cam",
                "cam_intrinsic",
                "cam_distortion",
                "image_wh",
            ],
            output_names=[
                "next_instance_feature",
                "next_anchor",
                "cls",
                "quality",
                "next_cached_feature",
                "next_cached_anchor",
                "cached_confidence",
            ],
            opset_version=args.opset,
            do_constant_folding=True,
            verbose=False,
        )
        print(f"[OK] Exported: {head_next_path}")

    if args.validate_ort:
        import onnxruntime as ort

        for name in ["backbone.onnx", "head_first.onnx", "head_next.onnx"]:
            p = out_dir / name
            if not p.exists():
                continue
            sess = ort.InferenceSession(
                str(p),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            print(f"[ORT] Loaded: {p.name} | inputs={len(sess.get_inputs())} outputs={len(sess.get_outputs())}")


if __name__ == "__main__":
    main()
