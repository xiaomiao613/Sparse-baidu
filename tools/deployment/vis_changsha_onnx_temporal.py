from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Fixed palette for track-id consistent coloring (BGR for cv2), aligned with vis_changsha_with_instanceBank.py.
_COLOR_PALETTE = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 0),
    (0, 128, 0),
    (0, 0, 128),
    (128, 128, 0),
    (128, 0, 128),
    (0, 128, 128),
    (64, 64, 64),
    (192, 192, 192),
    (0, 64, 255),
    (255, 64, 0),
    (64, 255, 0),
    (0, 255, 64),
    (255, 0, 64),
    (64, 0, 255),
]


def _parse_args():
    p = argparse.ArgumentParser(
        description=(
            "ONNX temporal visualization aligned to vis_changsha_with_instanceBank.py:\n"
            " - preprocessing via Compose(LoadMultiImageDiffSizeFromFiles->ResizeCropImage->NormalizeMultiviewImage->Adaptor)\n"
            " - ONNX inference via backbone/head_first/head_next\n"
            " - unnormalize + undistort + draw + save per frame"
        )
    )
    p.add_argument(
        "--config",
        default="projects/configs/sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py",
        help="Config path (used to get img_norm_cfg + decoder + anchor init).",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Checkpoint path (.pth) used only when ONNX dir has no init_state.npz. "
            "If export_meta.json exists in --onnx-dir, its checkpoint will be used by default."
        ),
    )
    p.add_argument(
        "--onnx-dir",
        default="work_dirs/exported_onnx_7v_temporal",
        help="Directory containing backbone.onnx/head_first.onnx/head_next.onnx",
    )
    p.add_argument("--cam-json", default="changsha_cam_new.json")
    p.add_argument("--image-root", default="/defaultShare/wangbin/bev/1215_changsha")
    p.add_argument("--out-dir", default="vis_output/onnx_vis")
    p.add_argument("--start", type=int, default=1, help="Start frame number (1-based).")
    p.add_argument("--max-frames", type=int, default=200)
    p.add_argument("--fps", type=float, default=22.0)
    p.add_argument("--timestamp-unit", choices=["ms", "s"], default="ms", help="Timestamp unit fed into InstanceBank.")
    p.add_argument("--vis-thr", type=float, default=0.35, help="Score threshold (建议与基线一致).")
    p.add_argument("--bev-range", type=float, default=float(os.environ.get("BEV_RANGE", 120)))
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="onnxruntime provider preference.")
    p.add_argument("--num-cams", type=int, default=7)
    p.add_argument("--save-prefix", default="detection", help="Output filename prefix.")
    return p.parse_args()


def _pick_providers(device: str):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _create_base_sample_from_camera_params(
    cam_json_path: str,
    image_root: str,
    frame_no: int = 1,
    base_timestamp_ms: float = 1754809255200.0288,
) -> Dict:
    import json

    with open(cam_json_path, "r", encoding="utf-8") as f:
        txt = f.read()
        try:
            camera_params = json.loads(txt)
        except json.JSONDecodeError:
            camera_params = json.loads(txt.replace("｛", "{").replace("｝", "}"))

    cam_name_to_idx = {
        "CAM_BACK": 3,
        "CAM_BACK_LEFT": 4,
        "CAM_BACK_RIGHT": 6,
        "CAM_FRONT": 0,
        "CAM_FRONT_LEFT": 2,
        "CAM_FRONT_LONG": 1,
        "CAM_FRONT_RIGHT": 5,
    }

    ordered_cameras: List[Tuple[int, Dict]] = []
    for cam_info in camera_params.get("camera_sensor_infos", []):
        name = cam_info.get("name")
        if name in cam_name_to_idx:
            ordered_cameras.append((cam_name_to_idx[name], cam_info))
    ordered_cameras.sort(key=lambda x: x[0])

    img_filenames = []
    cam_intrinsic = []
    lidar2img = []
    lidar2cam = []

    for _, cam_info in ordered_cameras:
        cam_name = cam_info["name"]
        img_filename = f"{image_root}/{cam_name}/frame_{frame_no:06d}.png"
        img_filenames.append(img_filename)

        K = np.array(
            [
                [cam_info["fx"], 0, cam_info["cx"]],
                [0, cam_info["fy"], cam_info["cy"]],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        D = np.array(cam_info.get("dist_coeffs", []), dtype=np.float32).reshape(-1)
        if D.size < 8:
            D = np.pad(D, (0, 8 - D.size), constant_values=0).astype(np.float32)
        else:
            D = D[:8].astype(np.float32)
        cam_intrinsic.append({"K": K, "D": D})

        sensor2ego = np.array(cam_info["sensor2ego"], dtype=np.float32)  # cam2lidar
        lidar2cam_matrix = np.linalg.inv(sensor2ego).astype(np.float32)
        lidar2cam.append(lidar2cam_matrix)

        proj_3x4 = np.zeros((3, 4), dtype=np.float32)
        proj_3x4[:3, :3] = K
        lidar2img_3x4 = proj_3x4 @ lidar2cam_matrix
        lidar2img_matrix = np.eye(4, dtype=np.float32)
        lidar2img_matrix[:3, :] = lidar2img_3x4
        lidar2img.append(lidar2img_matrix)

    if len(img_filenames) == 0:
        raise RuntimeError("No cameras loaded from cam json. Check `camera_sensor_infos` and cam_name_to_idx mapping.")

    # Baseline script uses a near-identity lidar2global; keep identity here unless you have real poses.
    lidar2global = np.eye(4, dtype=np.float32)

    return dict(
        timestamp=float(base_timestamp_ms),
        img_filename=img_filenames,
        lidar2global=lidar2global,
        lidar2img=lidar2img,
        cam_intrinsic=cam_intrinsic,
        lidar2cam=lidar2cam,
    )


def _build_pipeline(cfg) -> "Compose":
    from mmdet.datasets.pipelines import Compose

    test_pipeline_cfg = [
        dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
        dict(type="ResizeCropImage", size=(cfg.input_size[1], cfg.input_size[0])),  # (W,H)
        dict(type="NormalizeMultiviewImage", **cfg.img_norm_cfg),
        dict(type="BaiduGTSparse4DAdaptor"),
        dict(
            type="Collect",
            keys=[
                "img",
                "timestamp",
                "projection_mat",
                "image_wh",
                "cam_intrinsic",
                "cam_distortion",
                "lidar2cam",
            ],
            meta_keys=["T_global", "T_global_inv", "timestamp"],
        ),
    ]
    return Compose(test_pipeline_cfg)


def _try_load_export_init(onnx_dir: str):
    import json
    from pathlib import Path

    meta = None
    init = None

    p = Path(onnx_dir)
    meta_path = p / "export_meta.json"
    init_path = p / "init_state.npz"

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None

    if init_path.exists():
        try:
            import numpy as np

            init = np.load(str(init_path))
        except Exception:
            init = None

    return meta, init


def _build_decoder_and_init(cfg_path: str, checkpoint: Optional[str], num_cams: int, *, onnx_dir: str):
    from mmcv import Config
    from mmdet.models import build_detector

    cfg = Config.fromfile(cfg_path)
    if cfg.get("plugin", False):
        import projects.mmdet3d_plugin  # noqa: F401

    meta, init = _try_load_export_init(onnx_dir)
    meta_checkpoint = meta.get("checkpoint") if isinstance(meta, dict) else None
    if checkpoint is None and meta_checkpoint:
        checkpoint = meta_checkpoint

    # Make model config match ONNX export assumptions
    cfg.model["use_deformable_func"] = False
    cfg.model["img_backbone"]["with_cp"] = False
    cfg.model["head"]["deformable_model"]["use_deformable_func"] = False
    cfg.model["head"]["deformable_model"]["num_cams"] = int(num_cams)

    model = build_detector(cfg.model)
    if checkpoint:
        from mmcv.runner import load_checkpoint

        load_checkpoint(model, checkpoint, map_location="cpu", strict=False)
    model.eval()

    import numpy as np

    decoder = model.head.decoder

    if init is not None:
        try:
            base_anchor = np.asarray(init["base_anchor"], dtype=np.float32)
            base_instance_feature = np.asarray(init["base_instance_feature"], dtype=np.float32)
            num_temp = int(np.asarray(init["num_temp"]).reshape(-1)[0])
            default_time_interval = float(np.asarray(init["default_time_interval"]).reshape(-1)[0])
            max_time_interval = float(np.asarray(init["max_time_interval"]).reshape(-1)[0])
            decoder_score_threshold = float(np.asarray(init["decoder_score_threshold"]).reshape(-1)[0])
        except Exception:
            base_anchor = None
            base_instance_feature = None
            num_temp = None
            default_time_interval = None
            max_time_interval = None
            decoder_score_threshold = None
    else:
        base_anchor = None
        base_instance_feature = None
        num_temp = None
        default_time_interval = None
        max_time_interval = None
        decoder_score_threshold = None

    if base_anchor is None or base_instance_feature is None:
        if not checkpoint:
            raise ValueError("Missing init_state.npz in --onnx-dir and no --checkpoint provided.")
        base_anchor = model.head.instance_bank.anchor.detach().cpu().numpy().astype(np.float32)[None]
        base_instance_feature = model.head.instance_bank.instance_feature.detach().cpu().numpy().astype(np.float32)[None]
        num_temp = int(model.head.instance_bank.num_temp_instances)
        default_time_interval = float(model.head.instance_bank.default_time_interval)
        max_time_interval = float(model.head.instance_bank.max_time_interval)
        decoder_score_threshold = float(getattr(decoder, "score_threshold", 0.0))

    return (
        cfg,
        decoder,
        base_instance_feature,
        base_anchor,
        int(num_temp),
        float(default_time_interval),
        float(max_time_interval),
        float(decoder_score_threshold),
        checkpoint,
    )


def _draw_lidar_bbox3d_aligned(
    bboxes_3d,
    imgs,
    lidar2cams,
    Ks,
    *,
    bev_range: float,
    color,
    instance_ids=None,
    text: bool = True,
):
    """Keep visualization layout aligned with vis_changsha_with_instanceBank.py.

    NOTE: Do not re-implement grid/BEV placement here; it changes over time.
    Always call the canonical util.
    """
    from projects.mmdet3d_plugin.datasets.utils_for_undist_7cam import (
        draw_lidar_bbox3d,
    )

    return draw_lidar_bbox3d(
        bboxes_3d,
        imgs,
        lidar2cams,
        Ks,
        color=color,
        bev_range=bev_range,
        instance_ids=instance_ids,
        text=text,
    )


class _InstanceIdBank:
    """A tiny, visualization-only replica of InstanceBank's instance_id assignment.

    This is used to align ONNX visualization coloring with the PyTorch baseline
    (vis_changsha_with_instanceBank.py), where colors come from instance_id.
    """

    def __init__(self, num_anchor: int, num_temp: int):
        self.num_anchor = int(num_anchor)
        self.num_temp = int(num_temp)
        self.instance_id = None  # (B, num_anchor) with first num_temp aligned to cached
        self.prev_id = 0

    def reset(self):
        self.instance_id = None

    def get_instance_id(self, confidence: "torch.Tensor", *, threshold: float, topk_confidence: "torch.Tensor"):
        import torch

        if confidence.dim() == 1:
            confidence = confidence[None]
        if topk_confidence.dim() == 1:
            topk_confidence = topk_confidence[None]

        instance_id = torch.full((confidence.shape[0], confidence.shape[1]), -1, dtype=torch.long, device=confidence.device)
        if self.instance_id is not None and self.instance_id.shape[0] == instance_id.shape[0]:
            n = min(self.instance_id.shape[1], instance_id.shape[1])
            instance_id[:, :n] = self.instance_id[:, :n]

        mask = instance_id < 0
        if threshold is not None:
            mask = mask & (confidence >= float(threshold))

        num_new = int(mask.sum().item())
        if num_new > 0:
            new_ids = torch.arange(num_new, device=instance_id.device, dtype=torch.long) + int(self.prev_id)
            instance_id[torch.where(mask)] = new_ids
            self.prev_id += num_new

        if self.num_temp > 0:
            k = min(self.num_temp, confidence.shape[1])
            _, idx = torch.topk(topk_confidence, k=k, dim=1)
            b = torch.arange(idx.shape[0], device=idx.device)[:, None]
            cached_ids = instance_id[b, idx]
            pad = instance_id.new_full((idx.shape[0], confidence.shape[1] - k), -1)
            self.instance_id = torch.cat([cached_ids, pad], dim=1)

        return instance_id


def main():
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build decoder + anchor init (PyTorch side, CPU)
    (
        cfg,
        decoder,
        base_instance_feature,
        base_anchor,
        num_temp,
        default_dt,
        max_dt,
        decoder_score_thr,
        resolved_ckpt,
    ) = _build_decoder_and_init(
        args.config, args.checkpoint, args.num_cams, onnx_dir=args.onnx_dir
    )
    if not hasattr(cfg, "input_size"):
        raise ValueError("Config missing `input_size`. Expected (H,W).")

    # Align pipeline registry (PIPELINES/PLUGIN_LAYERS)
    import projects.mmdet3d_plugin  # noqa: F401

    pipeline = _build_pipeline(cfg)

    # Build ONNX sessions
    import onnxruntime as ort

    providers = _pick_providers(args.device)
    backbone_sess = ort.InferenceSession(str(Path(args.onnx_dir) / "backbone.onnx"), providers=providers)
    head_first_sess = ort.InferenceSession(str(Path(args.onnx_dir) / "head_first.onnx"), providers=providers)
    head_next_sess = ort.InferenceSession(str(Path(args.onnx_dir) / "head_next.onnx"), providers=providers)

    # Base sample (frame_000001)
    base_sample = _create_base_sample_from_camera_params(args.cam_json, args.image_root, frame_no=1)
    base_timestamp = float(base_sample["timestamp"])
    if args.timestamp_unit == "s":
        base_timestamp = base_timestamp / 1000.0
    dt = (1000.0 / args.fps) if args.timestamp_unit == "ms" else (1.0 / args.fps)

    # Temporal state (externalized InstanceBank)
    prev_cached_feature = np.zeros((1, num_temp, 256), dtype=np.float32)
    prev_cached_anchor = np.zeros((1, num_temp, 11), dtype=np.float32)
    prev_timestamp = None
    prev_T_global = None

    time_interval = np.array([default_dt], dtype=np.float32)

    import torch
    import matplotlib.pyplot as plt
    from mmcv.parallel import DataContainer

    mean = np.array(cfg.img_norm_cfg["mean"], dtype=np.float32)
    std = np.array(cfg.img_norm_cfg["std"], dtype=np.float32)

    id_bank = _InstanceIdBank(num_anchor=int(base_anchor.shape[1]), num_temp=int(num_temp))
    instance_id_threshold = float(decoder_score_thr) if decoder_score_thr > 0 else float(args.vis_thr)

    if resolved_ckpt:
        print(f"[INIT] checkpoint={resolved_ckpt}")
    else:
        print("[INIT] checkpoint=(none, using init_state.npz only)")
    print(f"[INIT] instance_id_threshold={instance_id_threshold} | num_temp={num_temp} | max_dt={max_dt}")

    for step in range(args.max_frames):
        frame_no = int(args.start) + step
        current_sample = copy.deepcopy(base_sample)
        cur_timestamp_value = base_timestamp + (frame_no - 1) * dt
        current_sample["timestamp"] = float(cur_timestamp_value)
        current_sample["img_filename"] = [
            path.replace("frame_000001", f"frame_{frame_no:06d}") for path in current_sample["img_filename"]
        ]

        try:
            data = pipeline(current_sample)
        except FileNotFoundError as e:
            print(f"[STOP] missing frame file: {e}")
            break

        img_dc = data["img"]
        img_tensor = img_dc.data if isinstance(img_dc, DataContainer) else img_dc  # (N,3,H,W)
        img = img_tensor.unsqueeze(0).detach().cpu().numpy().astype(np.float32)  # (1,N,3,H,W)

        projection_mat = np.expand_dims(np.asarray(data["projection_mat"], dtype=np.float32), axis=0)
        lidar2cam = np.expand_dims(np.asarray(data["lidar2cam"], dtype=np.float32), axis=0)
        cam_intrinsic = np.expand_dims(np.asarray(data["cam_intrinsic"], dtype=np.float32), axis=0)
        cam_distortion = np.expand_dims(np.asarray(data["cam_distortion"], dtype=np.float32), axis=0)
        image_wh = np.expand_dims(np.asarray(data["image_wh"], dtype=np.float32), axis=0)

        # Pose for temporal projection (match InstanceBank: T_prev2cur = T_cur_inv @ T_prev)
        img_metas_dc = data.get("img_metas", None)
        img_metas = img_metas_dc.data if isinstance(img_metas_dc, DataContainer) else img_metas_dc
        if isinstance(img_metas, dict):
            T_global = np.asarray(img_metas.get("T_global", np.eye(4)), dtype=np.float32)
            T_global_inv = np.asarray(img_metas.get("T_global_inv", np.eye(4)), dtype=np.float32)
        else:
            T_global = np.eye(4, dtype=np.float32)
            T_global_inv = np.eye(4, dtype=np.float32)

        if prev_T_global is None:
            T_prev2cur = np.eye(4, dtype=np.float32)[None]
        else:
            T_prev2cur = (T_global_inv @ prev_T_global).astype(np.float32)[None]

        # backbone
        feat1, feat2, feat3, feat4 = backbone_sess.run(None, {"img": img})

        cur_timestamp = np.array([float(cur_timestamp_value)], dtype=np.float32)

        if prev_timestamp is None:
            next_instance_feature, next_anchor, cls, quality = head_first_sess.run(
                None,
                dict(
                    feat1=feat1,
                    feat2=feat2,
                    feat3=feat3,
                    feat4=feat4,
                    instance_feature=base_instance_feature,
                    anchor=base_anchor,
                    time_interval=time_interval,
                    projection_mat=projection_mat,
                    lidar2cam=lidar2cam,
                    cam_intrinsic=cam_intrinsic,
                    cam_distortion=cam_distortion,
                    image_wh=image_wh,
                ),
            )

            # Build cache from head_first outputs (InstanceBank.cache equivalent)
            conf = 1.0 / (1.0 + np.exp(-np.max(cls, axis=-1)))  # (1,900)
            conf_t = torch.from_numpy(conf)
            feat_t = torch.from_numpy(next_instance_feature)
            anc_t = torch.from_numpy(next_anchor)
            _, idx = torch.topk(conf_t, k=num_temp, dim=1)
            b = torch.arange(idx.shape[0])[:, None]
            prev_cached_feature = feat_t[b, idx].numpy()
            prev_cached_anchor = anc_t[b, idx].numpy()
        else:
            (
                next_instance_feature,
                next_anchor,
                cls,
                quality,
                next_cached_feature,
                next_cached_anchor,
                cached_conf,
            ) = head_next_sess.run(
                None,
                dict(
                    feat1=feat1,
                    feat2=feat2,
                    feat3=feat3,
                    feat4=feat4,
                    instance_feature=base_instance_feature,
                    anchor=base_anchor,
                    prev_cached_feature=prev_cached_feature,
                    prev_cached_anchor=prev_cached_anchor,
                    prev_timestamp=prev_timestamp,
                    cur_timestamp=cur_timestamp,
                    T_prev2cur=T_prev2cur,
                    projection_mat=projection_mat,
                    lidar2cam=lidar2cam,
                    cam_intrinsic=cam_intrinsic,
                    cam_distortion=cam_distortion,
                    image_wh=image_wh,
                ),
            )
            prev_cached_feature = next_cached_feature
            prev_cached_anchor = next_cached_anchor

        # reset visualization instance_id cache if dt breaks temporal continuity
        if prev_timestamp is not None:
            dt_val = float(cur_timestamp[0] - prev_timestamp[0])
            if abs(dt_val) > float(max_dt) + 1e-6:
                id_bank.reset()

        prev_timestamp = cur_timestamp
        prev_T_global = T_global

        # Unnormalize -> undistort (match vis_changsha_with_instanceBank.py)
        raw_imgs = img_tensor.permute(0, 2, 3, 1).detach().cpu().numpy()
        raw_imgs = raw_imgs * std + mean  # RGB if to_rgb=True

        new_imgs = []
        for i in range(raw_imgs.shape[0]):
            img_data_copy = raw_imgs[i].copy()
            K_copy = cam_intrinsic[0][i].copy()
            D_copy = cam_distortion[0][i].copy()
            new_imgs.append(cv2.undistort(img_data_copy, K_copy, D_copy, None, K_copy))
        new_imgs = np.stack(new_imgs, axis=0)

        # Decode anchors -> boxes and draw
        pred_bbox3d = decoder.decode_box(torch.from_numpy(next_anchor[0]).float())
        confidence = torch.from_numpy(cls[0]).max(dim=-1).values.sigmoid()
        mask = confidence > float(args.vis_thr)
        num_det = int(mask.sum())

        # Assign instance_id + colors (aligned to baseline)
        conf_for_ids = confidence[None]
        instance_id_full = id_bank.get_instance_id(
            conf_for_ids,
            threshold=float(instance_id_threshold),
            topk_confidence=conf_for_ids,
        )
        ids_tensor = instance_id_full[0][mask]
        instance_ids = ids_tensor.detach().cpu().tolist() if num_det > 0 else None

        if num_det > 0 and instance_ids is not None:
            colors = [
                _COLOR_PALETTE[int(tid) % len(_COLOR_PALETTE)] if int(tid) >= 0 else (0, 255, 0)
                for tid in instance_ids
            ]
        else:
            colors = [(0, 255, 0)]

        vis_img = _draw_lidar_bbox3d_aligned(
            pred_bbox3d[mask],
            new_imgs,
            lidar2cam[0],
            cam_intrinsic[0],
            bev_range=float(args.bev_range),
            color=colors,
            instance_ids=instance_ids,
            text=True,
        )

        out_path = out_dir / f"{args.save_prefix}{frame_no}.png"
        plt.imsave(str(out_path), vis_img.astype(np.uint8))
        print(f"[{frame_no:06d}] saved {out_path}")


if __name__ == "__main__":
    main()
