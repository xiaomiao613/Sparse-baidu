from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Pure deployment-friendly Changsha temporal ONNX inference:\n"
            " - No mmcv/mmdet pipeline\n"
            " - Preprocess: cv2 read + PIL resize/crop (aligned to ResizeCropImage) + numpy normalize\n"
            " - Inference: onnxruntime backbone/head_first/head_next\n"
            " - Postprocess: numpy 口径2 (fixed topK)\n"
            " - Visualization: allowed to import torch utilities (optional for deployment)\n"
        )
    )
    p.add_argument("--onnx-dir", default="work_dirs/exported_onnx_7v_temporal")
    p.add_argument(
        "--static-dir",
        default=None,
        help="Directory containing packed .npy static parameters (default: <onnx_dir>/static_npy).",
    )
    p.add_argument("--image-root", default="/defaultShare/wangbin/bev/1215_changsha")
    p.add_argument("--out-dir", default="vis_output/onnx_vis_pure")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=10)
    p.add_argument("--fps", type=float, default=22.0)
    p.add_argument("--timestamp-unit", choices=["ms", "s"], default="ms")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--save-prefix", default="detection")
    p.add_argument("--bev-range", type=float, default=float(os.environ.get("BEV_RANGE", 120)))

    # postprocess (口径2)
    p.add_argument("--topk", type=int, default=300)
    p.add_argument("--score-thr", type=float, default=None)
    p.add_argument("--no-quality", action="store_true")
    p.add_argument("--vis-thr", type=float, default=0.35, help="Draw boxes where score > vis_thr.")

    # visualization control
    p.add_argument("--no-vis", action="store_true", help="Skip drawing/saving images (inference only).")
    return p.parse_args()


def _pick_providers(device: str):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return 1.0 / (1.0 + np.exp(-x))


def _topk_indices_1d(scores: np.ndarray, k: int) -> np.ndarray:
    scores = scores.reshape(-1)
    n = int(scores.shape[0])
    k = min(int(k), n)
    if k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if k == n:
        return np.argsort(-scores).astype(np.int64)
    idx_part = np.argpartition(scores, -k)[-k:]
    idx = idx_part[np.argsort(-scores[idx_part])]
    return idx.astype(np.int64)


def _decode_box_numpy(box_undecoded: np.ndarray) -> np.ndarray:
    X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ = list(range(11))
    yaw = np.arctan2(box_undecoded[..., SIN_YAW], box_undecoded[..., COS_YAW]).astype(np.float32)
    size = np.exp(box_undecoded[..., [W, L, H]].astype(np.float32))
    out = np.concatenate(
        [
            box_undecoded[..., [X, Y, Z]].astype(np.float32),
            size,
            yaw[..., None],
            box_undecoded[..., VX:].astype(np.float32),
        ],
        axis=-1,
    )
    return out.astype(np.float32, copy=False)


def postprocess_sparsebox3d_k2_numpy(
    *,
    cls: np.ndarray,  # [B,A,C] logits
    next_anchor: np.ndarray,  # [B,A,11] undecoded
    quality: Optional[np.ndarray],  # [B,A,2] logits
    topk: int,
    score_thr: Optional[float],
    use_quality: bool,
) -> dict:
    if cls.ndim != 3:
        raise ValueError(f"expected cls [B,A,C], got {cls.shape}")
    if next_anchor.ndim != 3 or next_anchor.shape[-1] != 11:
        raise ValueError(f"expected next_anchor [B,A,11], got {next_anchor.shape}")
    if cls.shape[0] != next_anchor.shape[0] or cls.shape[1] != next_anchor.shape[1]:
        raise ValueError(f"cls/next_anchor mismatch: cls={cls.shape}, next_anchor={next_anchor.shape}")
    if quality is not None and (quality.shape[0] != cls.shape[0] or quality.shape[1] != cls.shape[1]):
        raise ValueError(f"quality shape mismatch: quality={quality.shape}, cls={cls.shape}")

    B, A, C = cls.shape
    K = int(min(int(topk), int(A * C)))

    cls_prob = _sigmoid(cls)  # [B,A,C]
    flat = cls_prob.reshape(B, A * C)  # [B, A*C]

    indices = np.zeros((B, K), dtype=np.int64)
    scores_origin = np.zeros((B, K), dtype=np.float32)
    for b in range(B):
        idx = _topk_indices_1d(flat[b], K)
        indices[b, : idx.shape[0]] = idx
        scores_origin[b, : idx.shape[0]] = flat[b, idx].astype(np.float32)

    anchor_idx = (indices // C).astype(np.int64)  # [B,K]
    labels = (indices % C).astype(np.int64)  # [B,K]

    scores = scores_origin.copy()
    if use_quality and quality is not None:
        CNS = 0
        centerness = _sigmoid(quality[..., CNS])  # [B,A]
        gathered = np.take_along_axis(centerness, anchor_idx, axis=1)  # [B,K]
        scores = (scores * gathered.astype(np.float32)).astype(np.float32)

        # Re-sort by fused scores
        order = np.argsort(-scores, axis=1).astype(np.int64)  # [B,K]
        scores = np.take_along_axis(scores, order, axis=1)
        scores_origin = np.take_along_axis(scores_origin, order, axis=1)
        labels = np.take_along_axis(labels, order, axis=1)
        anchor_idx = np.take_along_axis(anchor_idx, order, axis=1)

    if score_thr is None:
        valid = np.ones_like(scores_origin, dtype=bool)
    else:
        valid = scores_origin >= float(score_thr)

    boxes_undecoded = next_anchor[np.arange(B)[:, None], anchor_idx]  # [B,K,11]
    boxes = _decode_box_numpy(boxes_undecoded)  # [B,K,10]

    if score_thr is not None:
        scores = scores.copy()
        boxes = boxes.copy()
        labels = labels.copy()
        scores[~valid] = 0.0
        boxes[~valid] = 0.0
        labels[~valid] = -1

    return dict(boxes=boxes, scores=scores, labels=labels, valid=valid, anchor_idx=anchor_idx)


class _InstanceIdBankNumpy:
    def __init__(self, num_anchor: int, num_temp: int):
        self.num_anchor = int(num_anchor)
        self.num_temp = int(num_temp)
        self.instance_id = None  # [num_anchor]
        self.prev_id = 0

    def reset(self):
        self.instance_id = None

    def get_instance_id(self, *, confidence: np.ndarray, threshold: float) -> np.ndarray:
        confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
        if confidence.shape[0] != self.num_anchor:
            raise ValueError(f"confidence length mismatch: {confidence.shape[0]} != {self.num_anchor}")

        instance_id = np.full((self.num_anchor,), -1, dtype=np.int64)
        if self.instance_id is not None:
            n = min(self.instance_id.shape[0], instance_id.shape[0])
            instance_id[:n] = self.instance_id[:n]

        mask = (instance_id < 0) & (confidence >= float(threshold))
        num_new = int(mask.sum())
        if num_new > 0:
            new_ids = (np.arange(num_new, dtype=np.int64) + int(self.prev_id)).astype(np.int64)
            instance_id[np.where(mask)[0]] = new_ids
            self.prev_id += num_new

        if self.num_temp > 0:
            k = min(int(self.num_temp), int(self.num_anchor))
            idx = _topk_indices_1d(confidence, k=k)
            cached_ids = instance_id[idx]
            pad = np.full((self.num_anchor - k,), -1, dtype=np.int64)
            self.instance_id = np.concatenate([cached_ids, pad], axis=0)

        return instance_id


def _resize_crop_image_bgr(img_bgr: np.ndarray, *, target_w: int, target_h: int) -> np.ndarray:
    H_orig, W_orig = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    scale_w_needed = target_w / float(W_orig)
    scale_h_needed = target_h / float(H_orig)
    scale = max(scale_w_needed, scale_h_needed)
    new_w = int(math.ceil(W_orig * scale))
    new_h = int(math.ceil(H_orig * scale))
    crop_y_start = max(0, new_h - target_h)
    crop_x_start = max(0, (new_w - target_w) // 2)

    img_pil = Image.fromarray(np.uint8(img_bgr))
    img_pil = img_pil.resize((new_w, new_h), Image.BILINEAR)
    img_np = np.array(img_pil).astype(np.float32)
    final = img_np[crop_y_start : crop_y_start + target_h, crop_x_start : crop_x_start + target_w]
    if final.shape[0] != target_h or final.shape[1] != target_w:
        raise RuntimeError(f"cropped image size mismatch, got {final.shape[:2]}, expected {(target_h, target_w)}")
    return final


def _infer_hw_and_num_temp_from_onnx(*, onnx_dir: Path, device: str) -> Tuple[Tuple[int, int], int]:
    import onnxruntime as ort

    providers = _pick_providers(device)
    backbone_sess = ort.InferenceSession(str(onnx_dir / "backbone.onnx"), providers=providers)
    shp = backbone_sess.get_inputs()[0].shape  # [1,7,3,H,W]
    if len(shp) < 5 or not isinstance(shp[3], int) or not isinstance(shp[4], int):
        raise RuntimeError(f"cannot infer input_hw from backbone input shape: {shp}")
    target_h, target_w = int(shp[3]), int(shp[4])

    head_next_sess = ort.InferenceSession(str(onnx_dir / "head_next.onnx"), providers=providers)
    inp = {i.name: i.shape for i in head_next_sess.get_inputs()}
    prev_cached_shape = inp.get("prev_cached_feature")
    if not prev_cached_shape or len(prev_cached_shape) < 3 or not isinstance(prev_cached_shape[1], int):
        raise RuntimeError(f"cannot infer num_temp from head_next prev_cached_feature shape: {prev_cached_shape}")
    num_temp = int(prev_cached_shape[1])
    return (target_h, target_w), num_temp


def _load_optional(static_dir: Path, name: str):
    p = static_dir / f"{name}.npy"
    if not p.exists():
        return None
    return np.load(str(p), allow_pickle=False)


def _load_static(*, static_dir: Path, onnx_dir: Path, device: str) -> dict:
    cam_names_arr = _load_optional(static_dir, "camera_names")
    if cam_names_arr is None:
        raise FileNotFoundError(f"missing {static_dir/'camera_names.npy'}")
    cam_names = cam_names_arr.tolist()
    cam_names = [str(x) for x in cam_names]

    # input_hw may be omitted in lite mode; infer from backbone.onnx.
    input_hw = _load_optional(static_dir, "input_hw")
    if input_hw is not None:
        input_hw = input_hw.reshape(-1)
        target_h, target_w = int(input_hw[0]), int(input_hw[1])
        _, num_temp_infer = _infer_hw_and_num_temp_from_onnx(onnx_dir=onnx_dir, device=device)
    else:
        (target_h, target_w), num_temp_infer = _infer_hw_and_num_temp_from_onnx(onnx_dir=onnx_dir, device=device)

    img_mean = _load_optional(static_dir, "img_mean")
    img_std = _load_optional(static_dir, "img_std")
    img_to_rgb = _load_optional(static_dir, "img_to_rgb")
    if img_mean is None or img_std is None or img_to_rgb is None:
        raise FileNotFoundError("missing normalize npy (img_mean/img_std/img_to_rgb)")

    base_anchor = _load_optional(static_dir, "base_anchor")
    base_instance_feature = _load_optional(static_dir, "base_instance_feature")
    if base_anchor is None or base_instance_feature is None:
        raise FileNotFoundError("missing base state npy (base_anchor/base_instance_feature)")

    projection_mat = _load_optional(static_dir, "projection_mat")
    lidar2cam = _load_optional(static_dir, "lidar2cam")
    cam_intrinsic = _load_optional(static_dir, "cam_intrinsic")
    cam_distortion = _load_optional(static_dir, "cam_distortion")
    if projection_mat is None or lidar2cam is None or cam_intrinsic is None or cam_distortion is None:
        raise FileNotFoundError("missing static meta npy (projection_mat/lidar2cam/cam_intrinsic/cam_distortion)")

    image_wh = _load_optional(static_dir, "image_wh")
    if image_wh is None:
        # head expects [B,N,2] W,H; generate from inferred input_hw
        image_wh = np.tile(np.asarray([[target_w, target_h]], dtype=np.float32), (len(cam_names), 1))

    num_temp_arr = _load_optional(static_dir, "num_temp")
    num_temp = int(num_temp_arr.reshape(-1)[0]) if num_temp_arr is not None else int(num_temp_infer)

    default_dt_arr = _load_optional(static_dir, "default_time_interval")
    default_time_interval = float(default_dt_arr.reshape(-1)[0]) if default_dt_arr is not None else 0.5

    max_dt_arr = _load_optional(static_dir, "max_time_interval")
    max_time_interval = float(max_dt_arr.reshape(-1)[0]) if max_dt_arr is not None else 2.0

    decoder_thr_arr = _load_optional(static_dir, "decoder_score_threshold")
    decoder_score_threshold = float(decoder_thr_arr.reshape(-1)[0]) if decoder_thr_arr is not None else 0.0

    orig_hw = _load_optional(static_dir, "orig_hw")

    return dict(
        camera_names=cam_names,
        target_h=target_h,
        target_w=target_w,
        img_mean=np.asarray(img_mean, dtype=np.float32).reshape(-1),
        img_std=np.asarray(img_std, dtype=np.float32).reshape(-1),
        img_to_rgb=bool(int(np.asarray(img_to_rgb).reshape(-1)[0])),
        projection_mat=np.asarray(projection_mat, dtype=np.float32),
        lidar2cam=np.asarray(lidar2cam, dtype=np.float32),
        cam_intrinsic=np.asarray(cam_intrinsic, dtype=np.float32),
        cam_distortion=np.asarray(cam_distortion, dtype=np.float32),
        image_wh=np.asarray(image_wh, dtype=np.float32),
        orig_hw=np.asarray(orig_hw, dtype=np.int64) if orig_hw is not None else None,
        base_anchor=np.asarray(base_anchor, dtype=np.float32),
        base_instance_feature=np.asarray(base_instance_feature, dtype=np.float32),
        num_temp=num_temp,
        default_time_interval=default_time_interval,
        max_time_interval=max_time_interval,
        decoder_score_threshold=decoder_score_threshold,
    )


def _expand_batch(x: np.ndarray) -> np.ndarray:
    return np.expand_dims(np.asarray(x), axis=0).astype(np.float32, copy=False)


def main():
    args = _parse_args()
    onnx_dir = Path(args.onnx_dir)
    static_dir = Path(args.static_dir) if args.static_dir else (onnx_dir / "static_npy")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    st = _load_static(static_dir=static_dir, onnx_dir=onnx_dir, device=args.device)
    cam_names = st["camera_names"]
    N = len(cam_names)
    target_h, target_w = int(st["target_h"]), int(st["target_w"])

    # Fixed meta tensors (batch=1)
    projection_mat = _expand_batch(st["projection_mat"])  # [1,N,4,4]
    lidar2cam = _expand_batch(st["lidar2cam"])  # [1,N,4,4]
    cam_intrinsic = _expand_batch(st["cam_intrinsic"])  # [1,N,3,3]
    cam_distortion = _expand_batch(st["cam_distortion"])  # [1,N,8]
    image_wh = _expand_batch(st["image_wh"])  # [1,N,2] (generated if missing in lite pack)

    base_anchor = st["base_anchor"].astype(np.float32, copy=False)
    base_instance_feature = st["base_instance_feature"].astype(np.float32, copy=False)
    num_temp = int(st["num_temp"])
    default_dt = float(st["default_time_interval"])
    max_dt = float(st["max_time_interval"])
    decoder_score_thr = float(st["decoder_score_threshold"])

    score_thr = args.score_thr
    if score_thr is None and decoder_score_thr > 0:
        score_thr = decoder_score_thr
    use_quality = not bool(args.no_quality)

    # ORT sessions
    import onnxruntime as ort

    providers = _pick_providers(args.device)
    backbone_sess = ort.InferenceSession(str(onnx_dir / "backbone.onnx"), providers=providers)
    head_first_sess = ort.InferenceSession(str(onnx_dir / "head_first.onnx"), providers=providers)
    head_next_sess = ort.InferenceSession(str(onnx_dir / "head_next.onnx"), providers=providers)

    # timestamps
    base_timestamp = 1754809255200.0288
    if args.timestamp_unit == "s":
        base_timestamp = base_timestamp / 1000.0
    dt = (1000.0 / args.fps) if args.timestamp_unit == "ms" else (1.0 / args.fps)

    # temporal state (externalized)
    prev_cached_feature = np.zeros((1, num_temp, 256), dtype=np.float32)
    prev_cached_anchor = np.zeros((1, num_temp, 11), dtype=np.float32)
    prev_timestamp = None
    prev_T_global = None
    time_interval = np.array([default_dt], dtype=np.float32)

    # visualization-only ids (optional)
    id_bank = _InstanceIdBankNumpy(num_anchor=int(base_anchor.shape[1]), num_temp=num_temp)
    instance_id_threshold = float(score_thr) if score_thr is not None else float(args.vis_thr)

    print(
        f"[INIT] static_dir={static_dir} | num_cams={N} | input_hw=({target_h},{target_w}) | num_temp={num_temp} | max_dt={max_dt}"
    )
    print(f"[INIT] postprocess=k2(topK={args.topk}, score_thr={score_thr}, use_quality={use_quality})")

    for step in range(int(args.max_frames)):
        frame_no = int(args.start) + step

        imgs_norm = []
        imgs_raw_rgb = []
        for cam_i, cam_name in enumerate(cam_names):
            img_path = Path(args.image_root) / cam_name / f"frame_{frame_no:06d}.png"
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img_bgr is None:
                print(f"[STOP] missing or unreadable: {img_path}")
                return
            H0, W0 = int(img_bgr.shape[0]), int(img_bgr.shape[1])
            if st["orig_hw"] is not None:
                exp_h0, exp_w0 = int(st["orig_hw"][cam_i, 0]), int(st["orig_hw"][cam_i, 1])
                if H0 != exp_h0 or W0 != exp_w0:
                    raise RuntimeError(
                        f"orig size changed for {cam_name}: got (H,W)=({H0},{W0}) expected ({exp_h0},{exp_w0}); "
                        f"static K/projection may be invalid"
                    )

            img_bgr = _resize_crop_image_bgr(img_bgr, target_w=target_w, target_h=target_h)  # float32 HWC
            img = img_bgr
            if st["img_to_rgb"]:
                img = img[..., ::-1]  # BGR->RGB

            mean = st["img_mean"].reshape(1, 1, -1)
            std = st["img_std"].reshape(1, 1, -1)
            img_norm = (img - mean) / std

            imgs_norm.append(img_norm.transpose(2, 0, 1))
            imgs_raw_rgb.append(img)  # already RGB if to_rgb else BGR

        img_tensor = np.stack(imgs_norm, axis=0).astype(np.float32)  # [N,3,H,W]
        img_batch = np.expand_dims(img_tensor, axis=0)  # [1,N,3,H,W]

        # backbone
        feat1, feat2, feat3, feat4 = backbone_sess.run(None, {"img": img_batch})

        cur_timestamp_value = base_timestamp + (frame_no - 1) * dt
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
            # cache for next frame: topk by per-anchor confidence (sigmoid(max(cls)))
            conf = _sigmoid(np.max(cls, axis=-1))[0]  # [A]
            idx = _topk_indices_1d(conf, k=num_temp)[None, :]
            prev_cached_feature = next_instance_feature[np.arange(1)[:, None], idx]
            prev_cached_anchor = next_anchor[np.arange(1)[:, None], idx]
        else:
            # no real pose: identity
            T_prev2cur = np.eye(4, dtype=np.float32)[None]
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

        if prev_timestamp is not None:
            dt_val = float(cur_timestamp[0] - prev_timestamp[0])
            if abs(dt_val) > float(max_dt) + 1e-6:
                id_bank.reset()

        prev_timestamp = cur_timestamp
        prev_T_global = np.eye(4, dtype=np.float32)

        pp = postprocess_sparsebox3d_k2_numpy(
            cls=cls,
            next_anchor=next_anchor,
            quality=quality,
            topk=int(args.topk),
            score_thr=score_thr,
            use_quality=use_quality,
        )
        boxes = pp["boxes"][0]  # [K,10]
        scores = pp["scores"][0]  # [K]
        draw_mask = scores > float(args.vis_thr)

        if args.no_vis:
            print(f"[{frame_no:06d}] done (no-vis)")
            continue

        # Unnormalize -> undistort (aligned to baseline expectations)
        raw_imgs = np.stack(imgs_raw_rgb, axis=0).astype(np.float32)  # [N,H,W,3]
        new_imgs = []
        for i in range(raw_imgs.shape[0]):
            img_data_copy = raw_imgs[i].copy()
            K_copy = cam_intrinsic[0][i].copy()
            D_copy = cam_distortion[0][i].copy()
            new_imgs.append(cv2.undistort(img_data_copy, K_copy, D_copy, None, K_copy))
        new_imgs = np.stack(new_imgs, axis=0)

        anchor_conf = _sigmoid(np.max(cls, axis=-1))[0]  # [A]
        per_anchor_id = id_bank.get_instance_id(confidence=anchor_conf, threshold=float(instance_id_threshold))
        det_anchor_idx = pp["anchor_idx"][0][draw_mask]
        instance_ids = per_anchor_id[det_anchor_idx].tolist() if det_anchor_idx.size > 0 else None
        if instance_ids is not None and len(instance_ids) > 0:
            palette = [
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
            colors = [palette[int(tid) % len(palette)] if int(tid) >= 0 else (0, 255, 0) for tid in instance_ids]
        else:
            colors = [(0, 255, 0)]

        # Visualization utility may import torch; allowed for non-deployment usage.
        from projects.mmdet3d_plugin.datasets.utils_for_undist_7cam import draw_lidar_bbox3d
        import matplotlib.pyplot as plt

        vis_img = draw_lidar_bbox3d(
            boxes[draw_mask],
            new_imgs,
            lidar2cam[0],
            cam_intrinsic[0],
            color=colors,
            instance_ids=instance_ids,
            text=True,
            bev_range=float(args.bev_range),
        )

        out_path = out_dir / f"{args.save_prefix}{frame_no}.png"
        plt.imsave(str(out_path), vis_img.astype(np.uint8))
        print(f"[{frame_no:06d}] saved {out_path}")


if __name__ == "__main__":
    main()
