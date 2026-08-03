import warnings
warnings.filterwarnings('ignore')
import os
import argparse
import time
from pathlib import Path
import json
import copy

import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
from mmcv import Config
from mmdet.models import build_detector
from mmcv.parallel import scatter

from mmdet.datasets.pipelines import Compose
from projects.mmdet3d_plugin.datasets.utils_for_undist_7cam import (
    draw_lidar_bbox3d,
    draw_lidar_bbox3d_on_img,
)

# -----------------------------
# Pipeline definition (keep same transforms as vis_changsha)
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


# -----------------------------
# Utilities

def _load_front_wide_from_car_config(img_path: str, car_config_path: str, sensor_name: str = "front_wide"):
    """Read car_config.txt and build a single-camera sample dict for the given image.

    Expected fields for the sensor: intrinsic.K, intrinsic.D, extrinsic.lidar2cam (4x4), extrinsic.lidar2img (3x4).
    """
    with open(car_config_path, "r", encoding="utf-8") as f:
        cfg_json = json.load(f)

    sensor = None
    for s in cfg_json.get("sensors", []):
        if s.get("name") == sensor_name:
            sensor = s
            break
    if sensor is None:
        raise ValueError(f"Sensor '{sensor_name}' not found in {car_config_path}")

    K = np.array(sensor["intrinsic"]["K"], dtype=np.float32)
    D = np.array(sensor["intrinsic"]["D"], dtype=np.float32)

    lidar2cam = np.array(sensor["extrinsic"]["lidar2cam"], dtype=np.float32)
    lidar2img = np.array(sensor["extrinsic"]["lidar2img"], dtype=np.float32)
    if lidar2img.shape == (3, 4):
        lidar2img_h = np.eye(4, dtype=np.float32)
        lidar2img_h[:3, :4] = lidar2img
    elif lidar2img.shape == (4, 4):
        lidar2img_h = lidar2img.astype(np.float32)
    else:
        raise ValueError(f"Unexpected lidar2img shape {lidar2img.shape}, expected (3,4) or (4,4)")

    sample = {
        "timestamp": float(time.time() * 1000.0),
        "img_filename": [str(img_path)],
        "lidar2global": np.eye(4, dtype=np.float32),
        "lidar2img": [lidar2img_h],
        "cam_intrinsic": [
            {
                "K": K,
                "D": D,
            }
        ],
        "lidar2cam": [lidar2cam.astype(np.float32)],
    }
    return sample


def _move_to_device(data, device):
    # replicate vis_changsha tensor conversion logic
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
            try:
                t = torch.stack(elems, dim=0)
            except Exception:
                flat = [e.flatten() if e.dim() > 0 else e.view(1) for e in elems]
                t = torch.nn.utils.rnn.pad_sequence(flat, batch_first=True)
        else:
            t = torch.tensor(v)
        data[k] = t.unsqueeze(0)

    if device.type == "cuda":
        gpu_id = device.index if device.index is not None else 0
        data = scatter(data, [gpu_id])[0]
    return data


# -----------------------------
# Core inference for a single image

def _run_single_image(
    img_path: Path,
    args,
    model,
    device,
    img_norm_mean,
    img_norm_std,
    out_dir: Path,
    explicit_out: Path = None,
):
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    base_sample = _load_front_wide_from_car_config(str(img_path), args.car_config)
    data = test_pipeline(copy.deepcopy(base_sample))
    data = _move_to_device(data, device)

    # add batch dimension for images to match model input shape (B, num_cams, C, H, W)
    data["img"] = data["img"].unsqueeze(0)

    with torch.no_grad():
        imgs = data["img"][0]  # shape (num_cams=1, 3, H, W)
        raw_imgs = imgs.permute(0, 2, 3, 1).cpu().numpy()
        raw_imgs = raw_imgs * img_norm_std + img_norm_mean
        new_imgs = raw_imgs

        feature_maps = model.extract_feat(data["img"], metas=data)
        model.head.instance_bank.reset()
        model_outs = model.head(feature_maps, data)

        pred_bbox3d = model.head.decoder.decode_box(model_outs["prediction"][-1][0])
        confidence = model_outs["classification"][-1].max(dim=-1)[0][0].sigmoid()
        mask = confidence > args.score_thr
        num_det = int(mask.sum())

        if num_det == 0:
            print(f"No detections above threshold {args.score_thr}; saving input. img={img_path}")
            img_det = new_imgs[0]
        else:
            if new_imgs.shape[0] == 1:
                img_det = draw_lidar_bbox3d_on_img(
                    pred_bbox3d[mask],
                    new_imgs[0],
                    data["lidar2cam"][0][0],
                    data["cam_intrinsic"][0][0],
                    color=(0, 255, 0),
                )
            else:
                img_det = draw_lidar_bbox3d(
                    pred_bbox3d[mask],
                    new_imgs,
                    data["lidar2cam"][0],
                    data["cam_intrinsic"][0],
                    color=[(0, 255, 0)] * num_det,
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        explicit_out
        if explicit_out is not None
        else out_dir / f"{img_path.stem}_det.png"
    )
    plt.imsave(out_path.as_posix(), img_det.astype(np.uint8))
    print(f"Saved visualization -> {out_path}")


# -----------------------------
# Main visualization (single image or batch directory)

def main():
    parser = argparse.ArgumentParser(description="Sparse4D front_wide visualization")
    parser.add_argument(
        "--img",
        help="Path to single input image (front_wide view)",
    )
    parser.add_argument(
        "--img-dir",
        help="Directory containing multiple front_wide images",
    )
    parser.add_argument(
        "--car-config",
        default="/defaultShare/default_group/human_factor_data/ground_truth_baidu/changsha_baiduGT/car_config.txt",
        help="Path to car_config.txt (default: changsha_baiduGT car_config)",
    )
    parser.add_argument(
        "--config-path",
        default=(
            "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/"
            "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_6V_cam2ego/"
            "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_6V_cam2ego.py"
        ),
        help="Path to Sparse4D config file (.py).",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/"
            "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_6V_cam2ego/"
            "iter_33059.pth"
        ),
        help="Path to model checkpoint (.pth).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output path for single image, "
            "or output directory for batch mode "
            "(default: vis_output[/<img_dir_name>] )"
        ),
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="1-based start index for batch images (optional, otherwise ask interactively)",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=None,
        help="Number of images to process in batch (optional, otherwise ask interactively)",
    )
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device id (default: 0)")
    parser.add_argument(
        "--score-thr", type=float, default=0.40, help="Confidence threshold for box visualization"
    )
    args = parser.parse_args()

    if not args.img and not args.img_dir:
        raise ValueError("Please provide either --img or --img-dir.")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ----------------- config & model -----------------
    checkpoint = args.checkpoint
    cfg = Config.fromfile(args.config_path)
    
    # Set single camera
    if "head" in cfg.model and "deformable_model" in cfg.model["head"]:
        cfg.model["head"]["deformable_model"]["num_cams"] = 1

    model = build_detector(cfg.model)
    model = model.to(device)
    state_dict = torch.load(checkpoint, map_location="cpu")["state_dict"]
    _ = model.load_state_dict(state_dict, strict=False)
    model.eval()

    img_norm_mean = np.array(cfg.img_norm_cfg["mean"])
    img_norm_std = np.array(cfg.img_norm_cfg["std"])

    # ----------------- run inference -----------------
    if args.img:
        img_path = Path(args.img)
        out_dir = Path("vis_output")
        explicit_out = Path(args.output) if args.output else None
        _run_single_image(
            img_path,
            args,
            model,
            device,
            img_norm_mean,
            img_norm_std,
            out_dir,
            explicit_out,
        )
    else:
        img_dir = Path(args.img_dir)
        if not img_dir.is_dir():
            raise NotADirectoryError(f"--img-dir is not a directory: {img_dir}")

        out_dir = Path(args.output) if args.output else Path("vis_output") / img_dir.name
        print(f"Batch mode: reading images from {img_dir}, saving to {out_dir}")

        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        img_files = sorted(
            [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
        )
        if not img_files:
            print(f"No images found in directory: {img_dir}")
            return

        total = len(img_files)
        print(f"Found {total} images in {img_dir}")

        start_index = args.start_index
        num_images = args.num_images

        if start_index is None:
            while True:
                resp = input(
                    f"Enter start index (1-{total}, default 1): "
                ).strip()
                if not resp:
                    start_index = 1
                    break
                try:
                    value = int(resp)
                    if 1 <= value <= total:
                        start_index = value
                        break
                    else:
                        print("Invalid index, out of range.")
                except ValueError:
                    print("Invalid input, please enter an integer.")

        if num_images is None:
            default_num = total - start_index + 1
            while True:
                resp = input(
                    f"Enter number of images to process (default {default_num}): "
                ).strip()
                if not resp:
                    num_images = default_num
                    break
                try:
                    value = int(resp)
                    if value > 0:
                        num_images = value
                        break
                    else:
                        print("Invalid number, must be > 0.")
                except ValueError:
                    print("Invalid input, please enter an integer.")

        if start_index < 1:
            start_index = 1
        if start_index > total:
            start_index = total
        end_index = min(start_index - 1 + num_images, total)

        selected_files = img_files[start_index - 1 : end_index]
        print(
            f"Processing images from index {start_index} to {end_index} "
            f"(count={len(selected_files)})"
        )

        for img_path in selected_files:
            _run_single_image(
                img_path,
                args,
                model,
                device,
                img_norm_mean,
                img_norm_std,
                out_dir,
                explicit_out=None,
            )


if __name__ == "__main__":
    main()
