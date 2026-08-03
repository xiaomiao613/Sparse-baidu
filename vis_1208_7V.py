#!/usr/bin/env python
# -*- coding: utf-8 -*-

# NOTE (2025-12-08): 7-view visualization currently outputs no detections,
# while single-view front_wide script detects normally. Pending investigation
# (possible causes: calibration mapping, num_cams alignment, data pipeline).

import warnings
warnings.filterwarnings("ignore")

import argparse
import copy
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import scatter
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector

from projects.mmdet3d_plugin.datasets.utils_for_undist_7cam import (
    draw_lidar_bbox3d_on_img,
    draw_lidar_bbox3d_on_bev,
)


# -----------------------------
# Pipeline (保持与 vis_1205_front_wide/vis_changsha 一致)
test_pipeline_cfg = [
    dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
    dict(type="ResizeCropImage", size=(704, 256)),
    dict(
        type="NormalizeMultiviewImage",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    ),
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

test_pipeline = Compose(test_pipeline_cfg)


CAM_NAME_TO_IDX = {
    "CAM_BACK": 0,
    "CAM_BACK_LEFT": 1,
    "CAM_BACK_RIGHT": 2,
    "CAM_FRONT": 3,
    "CAM_FRONT_LEFT": 4,
    "CAM_FRONT_LONG": 5,
    "CAM_FRONT_RIGHT": 6,
}

# car_config camera name -> (folder name, index)
CARCFG_TO_CAM = {
    "front_wide": ("CAM_FRONT", CAM_NAME_TO_IDX["CAM_FRONT"]),
    "front_narrow": ("CAM_FRONT_LONG", CAM_NAME_TO_IDX["CAM_FRONT_LONG"]),
    "back": ("CAM_BACK", CAM_NAME_TO_IDX["CAM_BACK"]),
    "left_front": ("CAM_FRONT_LEFT", CAM_NAME_TO_IDX["CAM_FRONT_LEFT"]),
    "left_back": ("CAM_BACK_LEFT", CAM_NAME_TO_IDX["CAM_BACK_LEFT"]),
    "right_front": ("CAM_FRONT_RIGHT", CAM_NAME_TO_IDX["CAM_FRONT_RIGHT"]),
    "right_back": ("CAM_BACK_RIGHT", CAM_NAME_TO_IDX["CAM_BACK_RIGHT"]),
}


def build_base_sample(car_config_path: str, data_root: str):
    with open(car_config_path, "r", encoding="utf-8") as f:
        car_cfg = json.load(f)

    cams = []
    for sensor in car_cfg["sensors"]:
        if sensor["name"] in CARCFG_TO_CAM:
            folder, idx = CARCFG_TO_CAM[sensor["name"]]
            cams.append((idx, folder, sensor))
    cams.sort(key=lambda x: x[0])

    cam_intrinsic, lidar2img, lidar2cam, img_filenames = [], [], [], []
    for _, folder, sensor in cams:
        K = np.array(sensor["intrinsic"]["K"], dtype=np.float32)
        D = np.array(sensor["intrinsic"]["D"], dtype=np.float32)
        cam_intrinsic.append({"K": K, "D": D})

        l2c = np.array(sensor["extrinsic"]["lidar2cam"], dtype=np.float32)
        lidar2cam.append(l2c)

        l2img_raw = np.array(sensor["extrinsic"]["lidar2img"], dtype=np.float32)
        if l2img_raw.shape == (3, 4):
            l2img = np.eye(4, dtype=np.float32)
            l2img[:3, :4] = l2img_raw
        elif l2img_raw.shape == (4, 4):
            l2img = l2img_raw
        else:
            raise ValueError(f"Unexpected lidar2img shape {l2img_raw.shape}")
        lidar2img.append(l2img)

        img_filenames.append(
            str(Path(data_root) / folder / "frame_000001.png")
        )

    sample = {
        "timestamp": float(time.time() * 1000.0),
        "img_filename": img_filenames,
        "lidar2global": np.eye(4, dtype=np.float32),
        "lidar2img": lidar2img,
        "cam_intrinsic": cam_intrinsic,
        "lidar2cam": lidar2cam,
    }
    return sample


def move_to_device(data, device):
    keys_to_batch = [
        "timestamp",
        "projection_mat",
        "cam_distortion",
        "lidar2cam",
        "image_wh",
        "cam_intrinsic",
    ]
    for k in keys_to_batch:
        if k not in data:
            continue
        v = data[k]
        if torch.is_tensor(v):
            t = v
        elif isinstance(v, np.ndarray):
            t = torch.from_numpy(v)
        elif isinstance(v, (list, tuple)):
            elems = []
            for e in v:
                if torch.is_tensor(e):
                    elems.append(e)
                elif isinstance(e, np.ndarray):
                    elems.append(torch.from_numpy(e))
                else:
                    elems.append(torch.tensor(e))
            t = torch.stack(elems, dim=0)
        else:
            t = torch.tensor(v)
        data[k] = t.unsqueeze(0)

    if device.type == "cuda":
        gpu_id = device.index if device.index is not None else 0
        data = scatter(data, [gpu_id])[0]
    return data


def arrange_3x3(bev_img, cam_imgs, cell_h=256, cell_w=704):
    """
    3x3 网格布局：
    [FL, F , FR]
    [BL, BEV, BR]
    [BK, BLACK, LONG]
    """
    canvas = np.zeros((cell_h * 3, cell_w * 3, 3), dtype=np.uint8)
    black = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

    def place(img, r, c):
        canvas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = img

    # Resize inputs to cell size to avoid shape mismatch
    def fit(img):
        if img.shape[0] != cell_h or img.shape[1] != cell_w:
            return cv2.resize(img, (cell_w, cell_h))
        return img

    cam_map = {
        (0, 0): CAM_NAME_TO_IDX["CAM_FRONT_LEFT"],
        (0, 1): CAM_NAME_TO_IDX["CAM_FRONT"],
        (0, 2): CAM_NAME_TO_IDX["CAM_FRONT_RIGHT"],
        (1, 0): CAM_NAME_TO_IDX["CAM_BACK_LEFT"],
        (1, 2): CAM_NAME_TO_IDX["CAM_BACK_RIGHT"],
        (2, 0): CAM_NAME_TO_IDX["CAM_BACK"],
        (2, 2): CAM_NAME_TO_IDX["CAM_FRONT_LONG"],
    }

    for (r, c), cam_idx in cam_map.items():
        place(fit(cam_imgs[cam_idx]), r, c)

    place(fit(bev_img), 1, 1)
    place(black, 2, 1)
    return canvas


def prepare_frame_sample(base_sample, idx, data_root):
    sample = copy.deepcopy(base_sample)
    names = []
    for path in sample["img_filename"]:
        new_path = path.replace("frame_000001", f"frame_{idx:06d}")
        names.append(new_path)
    sample["img_filename"] = names

    for p in names:
        if not Path(p).exists():
            print(f"[WARN] missing file: {p}, skip this frame.")
            return None
    return sample


def main():
    parser = argparse.ArgumentParser(
        description="Sparse4D 7-View batch visualization (3x3 grid + BEV)"
    )
    parser.add_argument(
        "--data-root",
        default="/defaultShare/wangbin/bev/1023_changsha",
        help="根目录，包含 7 个相机文件夹",
    )
    parser.add_argument(
        "--car-config",
        default="/defaultShare/default_group/human_factor_data/ground_truth_baidu/changsha_baiduGT/car_config.txt",
        help="相机标定 car_config 路径",
    )
    parser.add_argument(
        "--start-idx", type=int, default=1, help="起始帧序号 (包含)"
    )
    parser.add_argument(
        "--end-idx", type=int, default=5, help="结束帧序号 (不包含)"
    )
    parser.add_argument("--step", type=int, default=1, help="步长")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device id")
    parser.add_argument(
        "--score-thr", type=float, default=0.33, help="置信度阈值"
    )
    parser.add_argument(
        "--out-dir",
        default="vis_output/1023_changsha_7V",
        help="输出目录",
    )
    args = parser.parse_args()

    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")


    # config & checkpoint (与 1205 前向脚本保持一致)
   
    # checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/iter_27375.pth"
    # cfg = Config.fromfile(
    #     "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT.py"
    # )
    checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/iter_27375.pth"
    cfg = Config.fromfile(
        "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT.py"
    )

    if "head" in cfg.model and "deformable_model" in cfg.model["head"]:
        cfg.model["head"]["deformable_model"]["num_cams"] = 7

    model = build_detector(cfg.model)
    model = model.to(device)
    state_dict = torch.load(checkpoint, map_location="cpu")["state_dict"]
    _ = model.load_state_dict(state_dict, strict=False)
    model.eval()

    img_norm_mean = np.array(cfg.img_norm_cfg["mean"])
    img_norm_std = np.array(cfg.img_norm_cfg["std"])

    base_sample = build_base_sample(args.car_config, args.data_root)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(args.start_idx, args.end_idx, args.step):
        frame_sample = prepare_frame_sample(base_sample, idx, args.data_root)
        if frame_sample is None:
            continue

        data = test_pipeline(frame_sample)
        data = move_to_device(data, device)
        data["img"] = data["img"].unsqueeze(0)

        with torch.no_grad():
            raw_imgs = data["img"][0].permute(0, 2, 3, 1).cpu().numpy()
            raw_imgs = raw_imgs * img_norm_std + img_norm_mean
            raw_imgs = np.clip(raw_imgs, 0, 255).astype(np.uint8)

            feats = model.extract_feat(data["img"], metas=data)
            model.head.instance_bank.reset()
            outs = model.head(feats, data)

            pred_bbox3d = model.head.decoder.decode_box(outs["prediction"][-1][0])
            confidence = outs["classification"][-1].max(dim=-1)[0][0].sigmoid()
            mask = confidence > args.score_thr
            num_det = int(mask.sum())

            # 绘制每个相机
            drawn_imgs = []
            for i in range(len(raw_imgs)):
                if num_det > 0:
                    drawn = draw_lidar_bbox3d_on_img(
                        pred_bbox3d[mask],
                        raw_imgs[i],
                        data["lidar2cam"][0][i],
                        data["cam_intrinsic"][0][i],
                        color=(0, 255, 0),
                    )
                else:
                    drawn = raw_imgs[i]
                drawn_imgs.append(drawn)

            # BEV
            bev = draw_lidar_bbox3d_on_bev(
                pred_bbox3d[mask] if num_det > 0 else pred_bbox3d[:0],
                bev_size=704,  # square canvas for correct center
                bev_range=200,
                color=(0, 255, 0),
                thickness=3,
            )
            bev = cv2.rotate(bev, cv2.ROTATE_180)

            grid = arrange_3x3(bev, drawn_imgs, cell_h=256, cell_w=704)

        out_path = out_dir / f"frame_{idx:06d}_7V.png"
        cv2.imwrite(out_path.as_posix(), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"[INFO] saved -> {out_path}")


if __name__ == "__main__":
    main()
