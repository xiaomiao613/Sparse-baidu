import random
import numpy as np
from PIL import Image
from mmdet.datasets.builder import PIPELINES


def build_homography(resize, crop, flip, rotate_deg, out_size):
    """Compose 3x3 homography for resize -> crop -> flip -> rotate."""
    crop_x, crop_y, w, h = crop
    # NOTE: PIL.Image.rotate(+deg) is counter-clockwise visually in pixel coords (x right, y down).
    # Using the standard math rotation matrix directly in pixel coords flips the visual direction,
    # so we negate the angle here to keep projection/2D box updates consistent with the image.
    rotate = -np.deg2rad(rotate_deg)
    cos_t, sin_t = np.cos(rotate), np.sin(rotate)
    cx, cy = out_size[0] / 2.0, out_size[1] / 2.0  # w, h

    # resize
    T_resize = np.array([[resize, 0, 0], [0, resize, 0], [0, 0, 1]], dtype=np.float32)
    # crop (translate)
    T_crop = np.array([[1, 0, -crop_x], [0, 1, -crop_y], [0, 0, 1]], dtype=np.float32)
    # flip (horizontal)
    if flip:
        T_flip = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    else:
        T_flip = np.eye(3, dtype=np.float32)
    # rotate around center of cropped image
    T_to_center = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float32)
    T_rot = np.array([[cos_t, -sin_t, 0], [sin_t, cos_t, 0], [0, 0, 1]], dtype=np.float32)
    T_back = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float32)

    # total
    T = T_back @ T_rot @ T_to_center @ T_flip @ T_crop @ T_resize
    return T


@PIPELINES.register_module()
class PrepareImageInputs(object):
    """BaiduGT 版本的多相机加载+几何增强（缩放/裁剪/翻转/小角度旋转），并更新 K 与 lidar2img."""

    def __init__(self, data_config, is_train=False, sequential=False):
        self.data_config = data_config
        self.is_train = is_train
        self.sequential = sequential

    def choose_cams(self):
        cam_names = self.data_config["cams"]
        N = self.data_config.get("Ncams", len(cam_names))
        if self.is_train and N < len(cam_names):
            chosen = list(np.random.choice(cam_names, N, replace=False))
        else:
            chosen = cam_names
        return chosen

    def sample_augmentation(self, H, W):
        cfg = self.data_config
        fH, fW = cfg["input_size"]
        if self.is_train:
            resize = float(fW) / float(W)
            resize += np.random.uniform(*cfg["resize"])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*cfg["crop_h"])) * newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            flip = cfg["flip"] and np.random.choice([0, 1])
            rotate = np.random.uniform(*cfg["rot"])
        else:
            resize = float(fW) / float(W) + cfg.get("resize_test", 0.0)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(cfg["crop_h"])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            flip = False
            rotate = 0
        crop = (crop_w, crop_h, fW, fH)  # x, y, w, h
        return resize, resize_dims, crop, flip, rotate

    def __call__(self, results):
        cam_names_all = self.data_config["cams"]
        cam_to_idx = {name: idx for idx, name in enumerate(cam_names_all)}
        chosen = self.choose_cams()

        has_gt_2d = "gt_boxes_2d" in results and "gt_labels_2d" in results
        if has_gt_2d:
            ori_gt_boxes_2d = results["gt_boxes_2d"]
            ori_gt_labels_2d = results["gt_labels_2d"]
            new_gt_boxes_2d = []
            new_gt_labels_2d = []

        imgs = []
        cam_intrinsic = []
        lidar2cam = []
        lidar2img = []
        img_shape_list = []

        for cam_name in chosen:
            idx = cam_to_idx[cam_name]
            img_path = results["img_filename"][idx]
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            resize, resize_dims, crop, flip, rotate = self.sample_augmentation(H, W)

            # apply transforms to image
            img = img.resize(resize_dims, Image.BILINEAR)
            crop_x, crop_y, fW, fH = crop
            img = img.crop((crop_x, crop_y, crop_x + fW, crop_y + fH))
            if flip:
                img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
            if abs(rotate) > 1e-3:
                img = img.rotate(rotate, resample=Image.BILINEAR)

            img_np = np.array(img).astype(np.float32)  # RGB
            img_np = img_np[:, :, ::-1]  # to BGR

            # homography for projection update
            T_img = build_homography(resize, crop, flip, rotate, (fW, fH))

            K = results["cam_intrinsic"][idx]["K"].copy()
            K_homo = np.eye(4, dtype=np.float32)
            K_homo[:3, :3] = K
            lidar2cam_rt = results["lidar2cam"][idx].copy()

            # new K and projection
            K_new = T_img @ K
            K_homo_new = np.eye(4, dtype=np.float32)
            K_homo_new[:3, :3] = K_new
            lidar2img_rt = K_homo_new @ lidar2cam_rt

            if has_gt_2d:
                if idx < len(ori_gt_boxes_2d):
                    boxes_2d = ori_gt_boxes_2d[idx]
                    labels_2d = ori_gt_labels_2d[idx] if idx < len(ori_gt_labels_2d) else None
                else:
                    boxes_2d = None
                    labels_2d = None

                if boxes_2d is not None and len(boxes_2d) > 0:
                    boxes_np = np.asarray(boxes_2d, dtype=np.float32)
                    num_box = boxes_np.shape[0]
                    # 4 corners per box: (xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)
                    x1 = boxes_np[:, 0]
                    y1 = boxes_np[:, 1]
                    x2 = boxes_np[:, 2]
                    y2 = boxes_np[:, 3]
                    corners = np.stack(
                        [
                            np.stack([x1, y1], axis=-1),
                            np.stack([x2, y1], axis=-1),
                            np.stack([x2, y2], axis=-1),
                            np.stack([x1, y2], axis=-1),
                        ],
                        axis=1,
                    )  # [N,4,2]
                    pts = corners.reshape(-1, 2)
                    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
                    pts_h = np.concatenate([pts, ones], axis=-1)  # [N*4,3]
                    pts_new = (T_img @ pts_h.T).T
                    pts_new_xy = pts_new[:, :2] / np.clip(pts_new[:, 2:3], 1e-5, None)
                    pts_new_xy = pts_new_xy.reshape(num_box, 4, 2)
                    x_min = pts_new_xy[..., 0].min(axis=1)
                    y_min = pts_new_xy[..., 1].min(axis=1)
                    x_max = pts_new_xy[..., 0].max(axis=1)
                    y_max = pts_new_xy[..., 1].max(axis=1)

                    # clamp to image size after augmentation
                    x_min = np.clip(x_min, 0, fW)
                    x_max = np.clip(x_max, 0, fW)
                    y_min = np.clip(y_min, 0, fH)
                    y_max = np.clip(y_max, 0, fH)

                    valid = (x_max - x_min > 1) & (y_max - y_min > 1)
                    if labels_2d is not None:
                        labels_np = np.asarray(labels_2d, dtype=np.int64)
                        labels_np = labels_np[valid]
                    else:
                        labels_np = np.empty(0, dtype=np.int64)
                    boxes_new = np.stack(
                        [x_min[valid], y_min[valid], x_max[valid], y_max[valid]],
                        axis=-1,
                    ).astype(np.float32)
                    new_gt_boxes_2d.append(boxes_new)
                    new_gt_labels_2d.append(labels_np)
                else:
                    new_gt_boxes_2d.append(np.empty((0, 4), dtype=np.float32))
                    new_gt_labels_2d.append(np.empty(0, dtype=np.int64))

            imgs.append(img_np)
            cam_intrinsic.append({"K": K_new, "D": results["cam_intrinsic"][idx]["D"]})
            lidar2cam.append(lidar2cam_rt)
            lidar2img.append(lidar2img_rt)
            img_shape_list.append(img_np.shape)

        # stack
        results["img"] = np.stack(imgs, axis=0)
        results["cam_intrinsic"] = cam_intrinsic
        results["lidar2cam"] = lidar2cam
        results["lidar2img"] = lidar2img
        results["img_shape"] = [x.shape[:2] for x in imgs]
        # Keep ego aliases in sync (ref_frame="ego" mode).
        # Dataset may provide `ego2img/ego2cam` for semantic clarity, while this
        # pipeline updates K/projection per-image augmentation; if we don't
        # update the aliases, downstream adaptor may read stale matrices.
        if "ego2img" in results:
            results["ego2img"] = results["lidar2img"]
        if "ego2cam" in results:
            results["ego2cam"] = results["lidar2cam"]
        if has_gt_2d:
            results["gt_boxes_2d"] = new_gt_boxes_2d
            results["gt_labels_2d"] = new_gt_labels_2d

        return results


@PIPELINES.register_module()
class LoadAnnotationsBEVDepth(object):
    """占位：为兼容配置，当前不改动 3D 框，只原样返回，保持标注准确。"""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, results):
        return results
