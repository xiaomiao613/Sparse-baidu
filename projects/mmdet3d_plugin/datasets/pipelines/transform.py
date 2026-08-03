import numpy as np
import mmcv
import os
import time
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor


@PIPELINES.register_module()
class MultiScaleDepthMapGenerator(object):
    def __init__(
        self,
        downsample=1,
        max_depth=60,
        log_empty_depth=False,
        empty_depth_log_file="work_dirs/empty_depth_cam.log",
    ):
        if not isinstance(downsample, (list, tuple)):
            downsample = [downsample]
        self.downsample = downsample
        self.max_depth = max_depth
        self.log_empty_depth = log_empty_depth
        self.empty_depth_log_file = empty_depth_log_file
        self._log_dir_inited = False

    def _log_empty(self, input_dict, cam_idx, reason):
        if not self.log_empty_depth or not self.empty_depth_log_file:
            return
        try:
            if not self._log_dir_inited:
                log_dir = os.path.dirname(self.empty_depth_log_file)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                self._log_dir_inited = True

            img_paths = input_dict.get("img_filename")
            img_path = None
            if isinstance(img_paths, (list, tuple)) and cam_idx < len(img_paths):
                img_path = img_paths[cam_idx]

            sample_idx = input_dict.get("sample_idx")
            processed_timestamp = input_dict.get("processed_timestamp")
            pts_filename = input_dict.get("pts_filename")
            timestamp = input_dict.get("timestamp")
            now = time.time()
            line = (
                f"{now:.6f}\tcam={cam_idx}\treason={reason}"
                f"\tsample_idx={sample_idx}\tprocessed_timestamp={processed_timestamp}"
                f"\timg={img_path}\tpts={pts_filename}\ttimestamp={timestamp}\n"
            )
            with open(self.empty_depth_log_file, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            # best-effort logging; never crash training
            pass

    def __call__(self, input_dict):
        points = input_dict["points"][..., :3, None]
        num_cams = len(input_dict["lidar2img"])
        gt_depth = [[] for _ in self.downsample]
        for i, lidar2img in enumerate(input_dict["lidar2img"]):
            H, W = input_dict["img_shape"][i][:2]

            pts_cam = (
                np.squeeze(lidar2img[:3, :3] @ points, axis=-1)
                + lidar2img[:3, 3]
            )  # (N,3)
            depths = pts_cam[:, 2]
            # 仅保留前方且有正深度的点，避免 divide by zero/负深度投影
            mask = depths > 0.1
            empty_cam = not np.any(mask)

            if not empty_cam:
                pts_cam = pts_cam[mask]
                depths = depths[mask]
                pts_cam[:, 0] /= depths
                pts_cam[:, 1] /= depths

                U = np.round(pts_cam[:, 0]).astype(np.int32)
                V = np.round(pts_cam[:, 1]).astype(np.int32)
                mask_img = np.logical_and.reduce(
                    [V >= 0, V < H, U >= 0, U < W]
                )
                U, V, depths = U[mask_img], V[mask_img], depths[mask_img]
                if depths.size == 0:
                    empty_cam = True

            if empty_cam:
                self._log_empty(input_dict, i, reason="no_valid_projected_points")
            else:
                sort_idx = np.argsort(depths)[::-1]
                V_sorted, U_sorted, depths_sorted = (
                    V[sort_idx],
                    U[sort_idx],
                    depths[sort_idx],
                )
                depths_sorted = np.clip(depths_sorted, 0.1, self.max_depth)

            for j, downsample in enumerate(self.downsample):
                h, w = (int(H / downsample), int(W / downsample))
                if empty_cam:
                    depth_map = np.zeros([h, w], dtype=np.float32)
                else:
                    u = np.floor(U_sorted / downsample).astype(np.int32)
                    v = np.floor(V_sorted / downsample).astype(np.int32)
                    depth_map = np.ones([h, w], dtype=np.float32) * -1
                    depth_map[v, u] = depths_sorted
                gt_depth[j].append(depth_map)

        if num_cams > 0:
            # Ensure each scale has shape (Ncam, H, W) for collate/stack.
            input_dict["gt_depth"] = [np.stack(x) for x in gt_depth]
        else:
            input_dict["gt_depth"] = []
        return input_dict


@PIPELINES.register_module()
class NuScenesSparse4DAdaptor(object):
    def __init(self):
        pass

    def __call__(self, input_dict):
        input_dict["projection_mat"] = np.float32(
            np.stack(input_dict["lidar2img"])
        )
        input_dict["image_wh"] = np.ascontiguousarray(
            np.array(input_dict["img_shape"], dtype=np.float32)[:, :2][:, ::-1]
        )
        input_dict["T_global_inv"] = np.linalg.inv(input_dict["lidar2global"])
        input_dict["T_global"] = input_dict["lidar2global"]
        if "cam_intrinsic" in input_dict:
            input_dict["cam_intrinsic"] = np.float32(
                np.stack(input_dict["cam_intrinsic"])
            )
            input_dict["focal"] = input_dict["cam_intrinsic"][..., 0, 0]
            # input_dict["focal"] = np.sqrt(
            #     np.abs(np.linalg.det(input_dict["cam_intrinsic"][:, :2, :2]))
            # )
        if "instance_inds" in input_dict:
            input_dict["instance_id"] = input_dict["instance_inds"]

        if "gt_bboxes_3d" in input_dict:
            input_dict["gt_bboxes_3d"][:, 6] = self.limit_period(
                input_dict["gt_bboxes_3d"][:, 6], offset=0.5, period=2 * np.pi
            )
            input_dict["gt_bboxes_3d"] = DC(
                to_tensor(input_dict["gt_bboxes_3d"]).float()
            )
        if "gt_labels_3d" in input_dict:
            input_dict["gt_labels_3d"] = DC(
                to_tensor(input_dict["gt_labels_3d"]).long()
            )
        if "gt_boxes_2d" in input_dict:
            input_dict["gt_boxes_2d"] = [DC(to_tensor(b).float()) for b in input_dict["gt_boxes_2d"]]
        if "gt_labels_2d" in input_dict:
            input_dict["gt_labels_2d"] = [DC(to_tensor(l).long()) for l in input_dict["gt_labels_2d"]]

        imgs = [img.transpose(2, 0, 1) for img in input_dict["img"]]
        imgs = np.ascontiguousarray(np.stack(imgs, axis=0))
        input_dict["img"] = DC(to_tensor(imgs), stack=True)
        return input_dict

    def limit_period(
        self, val: np.ndarray, offset: float = 0.5, period: float = np.pi
    ) -> np.ndarray:
        limited_val = val - np.floor(val / period + offset) * period
        return limited_val


@PIPELINES.register_module()
class InstanceNameFilter(object):
    """Filter GT objects by their names.

    Args:
        classes (list[str]): List of class names to be kept for training.
    """

    def __init__(self, classes):
        self.classes = classes
        self.labels = list(range(len(self.classes)))

    def __call__(self, input_dict):
        """Call function to filter objects by their names.

        Args:
            input_dict (dict): Result dict from loading pipeline.

        Returns:
            dict: Results after filtering, 'gt_bboxes_3d', 'gt_labels_3d' \
                keys are updated in the result dict.
        """
        gt_labels_3d = input_dict["gt_labels_3d"]
        gt_bboxes_mask = np.array(
            [n in self.labels for n in gt_labels_3d], dtype=np.bool_
        )
        input_dict["gt_bboxes_3d"] = input_dict["gt_bboxes_3d"][gt_bboxes_mask]
        input_dict["gt_labels_3d"] = input_dict["gt_labels_3d"][gt_bboxes_mask]
        if "instance_inds" in input_dict:
            input_dict["instance_inds"] = input_dict["instance_inds"][
                gt_bboxes_mask
            ]

        return input_dict

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f"(classes={self.classes})"
        return repr_str


@PIPELINES.register_module()
class CircleObjectRangeFilter(object):
    def __init__(
        self, class_dist_thred=[52.5] * 5 + [31.5] + [42] * 3 + [31.5]
    ):
        self.class_dist_thred = class_dist_thred

    def __call__(self, input_dict):
        gt_bboxes_3d = input_dict["gt_bboxes_3d"]
        gt_labels_3d = input_dict["gt_labels_3d"]
        dist = np.sqrt(
            np.sum(gt_bboxes_3d[:, :2] ** 2, axis=-1)
        )
        mask = np.array([False] * len(dist))
        for label_idx, dist_thred in enumerate(self.class_dist_thred):
            mask = np.logical_or(
                mask,
                np.logical_and(gt_labels_3d == label_idx, dist <= dist_thred),
            )

        gt_bboxes_3d = gt_bboxes_3d[mask]
        gt_labels_3d = gt_labels_3d[mask]

        input_dict["gt_bboxes_3d"] = gt_bboxes_3d
        input_dict["gt_labels_3d"] = gt_labels_3d
        if "instance_inds" in input_dict:
            input_dict["instance_inds"] = input_dict["instance_inds"][mask]

        return input_dict

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f"(class_dist_thred={self.class_dist_thred})"
        return repr_str


@PIPELINES.register_module()
class NormalizeMultiviewImage(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        """
        results["img"] = [
            mmcv.imnormalize(img, self.mean, self.std, self.to_rgb)
            for img in results["img"]
        ]
        results["img_norm_cfg"] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb
        )
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f"(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})"
        return repr_str
