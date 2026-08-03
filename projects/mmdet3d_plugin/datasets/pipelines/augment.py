import torch

import numpy as np
from numpy import random
import mmcv
from mmdet.datasets.builder import PIPELINES
from PIL import Image
import copy
from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from shapely.geometry import MultiPoint, box
from typing import List, Tuple, Union

def post_process_coords(
    corner_coords: List, imsize: Tuple[int, int] = (1600, 900)
) -> Union[Tuple[float, float, float, float], None]:
    """Get the intersection of the convex hull of the reprojected bbox corners
    and the image canvas, return None if no intersection.

    Args:
        corner_coords (list[int]): Corner coordinates of reprojected
            bounding box.
        imsize (tuple[int]): Size of the image canvas.

    Return:
        tuple [float]: Intersection of the convex hull of the 2D box
            corners and the image canvas.
    """
    polygon_from_2d_box = MultiPoint(corner_coords).convex_hull
    img_canvas = box(0, 0, imsize[0], imsize[1])

    if polygon_from_2d_box.intersects(img_canvas):
        img_intersection = polygon_from_2d_box.intersection(img_canvas)
        intersection_coords = np.array(
            [coord for coord in img_intersection.exterior.coords])

        min_x = min(intersection_coords[:, 0])
        min_y = min(intersection_coords[:, 1])
        max_x = max(intersection_coords[:, 0])
        max_y = max(intersection_coords[:, 1])

        return min_x, min_y, max_x, max_y
    else:
        return None
    
@PIPELINES.register_module()
class ResizeCropFlipImage(object):
    def __call__(self, results):
        aug_config = results.get("aug_config")
        if aug_config is None:
            return results
        imgs = results["img"]
        N = len(imgs)
        new_imgs = []
        if "gt_bboxes_3d" in results:
            corners_3d = box3d_to_corners(results["gt_bboxes_3d"])
        if "gt_boxes_2d" in results:
            gt_boxes_2d = []
            gt_labels_2d = []
        for i in range(N):
            img, mat = self._img_transform(
                np.uint8(imgs[i]), aug_config,
            )
            new_imgs.append(np.array(img).astype(np.float32))
            results["lidar2img"][i] = mat @ results["lidar2img"][i]
            if "ego2img" in results:
                results["ego2img"][i] = results["lidar2img"][i]
            if "cam_intrinsic" in results:
                results["cam_intrinsic"][i][:3, :3] *= aug_config["resize"]
                # results["cam_intrinsic"][i][:3, :3] = (
                #     mat[:3, :3] @ results["cam_intrinsic"][i][:3, :3]
                # )
            h, w, _ = img.shape
            if "gt_boxes_2d" in results and "gt_bboxes_3d" in results:
                num_bbox = corners_3d.shape[0]
                gt_labels_3d = results["gt_labels_3d"]
                pts_4d = np.concatenate(
                    [corners_3d.reshape(-1, 3), np.ones((num_bbox * 8, 1))], axis=-1
                )
                lidar2img_rt = copy.deepcopy(results["lidar2img"][i]).reshape(4, 4)
                if isinstance(lidar2img_rt, torch.Tensor):
                    lidar2img_rt = lidar2img_rt.cpu().numpy()
                pts_2d = pts_4d @ lidar2img_rt.T
                
                pts_2d = pts_2d.reshape(num_bbox, 8, 4)
                gt_boxes_2d_per_cam = []
                gt_labels_2d_per_cam = []
                for j in range(num_bbox):
                    pt_2d = pts_2d[j]
                    label = gt_labels_3d[j]
                    # print(pt_2d.shape)
                    in_front = np.argwhere(pt_2d[:, 2] > 0).flatten()
                    pt_2d = pt_2d[in_front, :3]
                    pt_2d = pt_2d[:, :2] / pt_2d[:, 2:3]
                    
                    final_coords = post_process_coords(pt_2d[:, :2], (w, h))
                    if final_coords is None:
                        continue
                    elif label >= 0:
                        min_x, min_y, max_x, max_y = final_coords
                        box_w = max_x - min_x
                        box_h = max_y - min_y
                        if box_w > 4 and box_h > 4:
                            gt_boxes_2d_per_cam.append(list(final_coords))
                            gt_labels_2d_per_cam.append(label)
                        # print(gt_boxes_2d_per_cam)
                        # print(gt_labels_2d_per_cam)
                gt_boxes_2d.append(gt_boxes_2d_per_cam)
                gt_labels_2d.append(gt_labels_2d_per_cam)
                results["gt_boxes_2d"] = gt_boxes_2d
                results["gt_labels_2d"] = gt_labels_2d
                # for j in range(len(results["gt_boxes_2d"][i])):
                #     print('start', results["gt_boxes_2d"][i][j])
                #     x1, y1, x2, y2 = results["gt_boxes_2d"][i][j]
                #     points_2d = np.array([
                #         [x1, y1, 1],
                #         [x2, y1, 1],
                #         [x2, y2, 1],
                #         [x1, y2, 1]
                #     ]).T  # 3x4
                #     transformed = mat[:3, :3] @ points_2d
                #     transformed = transformed[:2] / transformed[2]
                #     x_min = np.min(transformed[0])
                #     y_min = np.min(transformed[1])
                #     x_max = np.max(transformed[0])
                #     y_max = np.max(transformed[1])

                #     results["gt_boxes_2d"][i][j] = [x_min, y_min, x_max, y_max]
                #     print('end', results["gt_boxes_2d"][i][j])
        results["img"] = new_imgs
        results["img_shape"] = [x.shape[:2] for x in new_imgs]
        return results

    def _img_transform(self, img, aug_configs):
        H, W = img.shape[:2]
        resize = aug_configs.get("resize", 1)
        resize_dims = (int(W * resize), int(H * resize))
        crop = aug_configs.get("crop", [0, 0, *resize_dims])
        flip = aug_configs.get("flip", False)
        rotate = aug_configs.get("rotate", 0)

        origin_dtype = img.dtype
        if origin_dtype != np.uint8:
            min_value = img.min()
            max_vaule = img.max()
            scale = 255 / (max_vaule - min_value)
            img = (img - min_value) * scale
            img = np.uint8(img)
        img = Image.fromarray(img)
        img = img.resize(resize_dims).crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)
        img = np.array(img).astype(np.float32)
        if origin_dtype != np.uint8:
            img = img.astype(np.float32)
            img = img / scale + min_value

        transform_matrix = np.eye(3)
        transform_matrix[:2, :2] *= resize
        transform_matrix[:2, 2] -= np.array(crop[:2])
        if flip:
            flip_matrix = np.array(
                [[-1, 0, crop[2] - crop[0]], [0, 1, 0], [0, 0, 1]]
            )
            transform_matrix = flip_matrix @ transform_matrix
        rotate = rotate / 180 * np.pi
        rot_matrix = np.array(
            [
                [np.cos(rotate), np.sin(rotate), 0],
                [-np.sin(rotate), np.cos(rotate), 0],
                [0, 0, 1],
            ]
        )
        rot_center = np.array([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        rot_matrix[:2, 2] = -rot_matrix[:2, :2] @ rot_center + rot_center
        transform_matrix = rot_matrix @ transform_matrix
        extend_matrix = np.eye(4)
        extend_matrix[:3, :3] = transform_matrix
        return img, extend_matrix


@PIPELINES.register_module()
class BBoxRotation(object):
    def __call__(self, results):
        angle = results["aug_config"]["rotate_3d"]
        rot_cos = np.cos(angle)
        rot_sin = np.sin(angle)

        rot_mat = np.array(
            [
                [rot_cos, -rot_sin, 0, 0],
                [rot_sin, rot_cos, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        rot_mat_inv = np.linalg.inv(rot_mat)

        num_view = len(results["lidar2img"])
        for view in range(num_view):
            results["lidar2img"][view] = (
                results["lidar2img"][view] @ rot_mat_inv
            )
            if "ego2img" in results:
                results["ego2img"][view] = results["lidar2img"][view]
            # DeformableFeatureAggregationDist projects with lidar2cam(+K,+D).
            # Keep lidar2cam consistent with the rotated reference frame.
            if "lidar2cam" in results:
                results["lidar2cam"][view] = (
                    results["lidar2cam"][view] @ rot_mat_inv
                )
                if "ego2cam" in results:
                    results["ego2cam"][view] = results["lidar2cam"][view]
        if "lidar2global" in results:
            results["lidar2global"] = results["lidar2global"] @ rot_mat_inv
            if "ego2global" in results:
                results["ego2global"] = results["lidar2global"]
        if "gt_bboxes_3d" in results:
            results["gt_bboxes_3d"] = self.box_rotate(
                results["gt_bboxes_3d"], angle
            )
        # Keep ego aliases consistent when present.
        if "ego2img" in results:
            results["ego2img"] = results["lidar2img"]
        if "ego2cam" in results and "lidar2cam" in results:
            results["ego2cam"] = results["lidar2cam"]
        if "ego2global" in results and "lidar2global" in results:
            results["ego2global"] = results["lidar2global"]
        return results

    @staticmethod
    def box_rotate(bbox_3d, angle):
        rot_cos = np.cos(angle)
        rot_sin = np.sin(angle)
        rot_mat_T = np.array(
            [[rot_cos, rot_sin, 0], [-rot_sin, rot_cos, 0], [0, 0, 1]]
        )
        bbox_3d[:, :3] = bbox_3d[:, :3] @ rot_mat_T
        bbox_3d[:, 6] += angle
        if bbox_3d.shape[-1] > 7:
            vel_dims = bbox_3d[:, 7:].shape[-1]
            bbox_3d[:, 7:] = bbox_3d[:, 7:] @ rot_mat_T[:vel_dims, :vel_dims]
        return bbox_3d


@PIPELINES.register_module()
class PhotoMetricDistortionMultiViewImage:
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.
    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels
    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (tuple): range of contrast.
        saturation_range (tuple): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(
        self,
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18,
    ):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        """Call function to perform photometric distortion on images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Result dict with images distorted.
        """
        imgs = results["img"]
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, (
                "PhotoMetricDistortion needs the input image of dtype np.float32,"
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            )
            # random brightness
            if random.randint(2):
                delta = random.uniform(
                    -self.brightness_delta, self.brightness_delta
                )
                img += delta

            # mode == 0 --> do random contrast first
            # mode == 1 --> do random contrast last
            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(
                        self.contrast_lower, self.contrast_upper
                    )
                    img *= alpha

            # convert color from BGR to HSV
            img = mmcv.bgr2hsv(img)

            # random saturation
            if random.randint(2):
                img[..., 1] *= random.uniform(
                    self.saturation_lower, self.saturation_upper
                )

            # random hue
            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            # convert color from HSV to BGR
            img = mmcv.hsv2bgr(img)

            # random contrast
            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(
                        self.contrast_lower, self.contrast_upper
                    )
                    img *= alpha

            # randomly swap channels
            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
        results["img"] = new_imgs
        # Keep ego aliases consistent when present.
        if "ego2img" in results:
            results["ego2img"] = results["lidar2img"]
        if "ego2cam" in results and "lidar2cam" in results:
            results["ego2cam"] = results["lidar2cam"]
        if "ego2global" in results and "lidar2global" in results:
            results["ego2global"] = results["lidar2global"]
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f"(\nbrightness_delta={self.brightness_delta},\n"
        repr_str += "contrast_range="
        repr_str += f"{(self.contrast_lower, self.contrast_upper)},\n"
        repr_str += "saturation_range="
        repr_str += f"{(self.saturation_lower, self.saturation_upper)},\n"
        repr_str += f"hue_delta={self.hue_delta})"
        return repr_str
