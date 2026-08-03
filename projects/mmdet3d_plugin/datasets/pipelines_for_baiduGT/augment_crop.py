import torch

import numpy as np
from numpy import random
import mmcv
from mmdet.datasets.builder import PIPELINES
from PIL import Image
import math # Import math module


@PIPELINES.register_module()
class ResizeCropImage_crop(object):
    def __init__(self, size=(704, 352)): # Add size parameter
        self.size = size

    def __call__(self, results):
        imgs = results["img"]
        N = len(imgs)
        new_imgs = []
        new_lidar2img_rts = []
        new_cam_intrinsics = []

        for i in range(N):
            img_data = imgs[i]
            cam_intrinsic_data = results["cam_intrinsic"][i]
            lidar2img_rt = results["lidar2img"][i]
            lidar2cam = results["lidar2cam"][i]
            K = cam_intrinsic_data['K']
            D = cam_intrinsic_data['D'] # Keep D for other potential uses if needed, but not for undistortion here

            # Handle resizing and cropping
            img, transform_matrix_resize, K_scaled = self._img_transform(
                img_data, target_size=self.size, K=K # Pass the original K
            )

            new_imgs.append(np.array(img).astype(np.float32))

            ###
            K_homo = np.zeros((4, 4), dtype=K_scaled.dtype)
            K_homo[:3, :3] = K_scaled
            K_homo[3, 3] = 1.0

            # 批量矩阵乘法 (N, 4, 4)
            lidar2img = np.matmul(K_homo, lidar2cam)
            ###
            new_lidar2img_rts.append(lidar2img)
            # Update lidar2img_rt for resizing: transform_matrix_resize @ lidar2img_rt
            # new_lidar2img_rts.append(transform_matrix_resize @ lidar2img_rt)


            # Update cam_intrinsic data with the scaled K from _img_transform
            cam_intrinsic_data['K'] = K_scaled
            new_cam_intrinsics.append(cam_intrinsic_data) # This will contain the updated K and original D
        stacked_img = np.stack(new_imgs, axis=0)
        results["img"] = stacked_img
        results["lidar2img"] = new_lidar2img_rts
        results["cam_intrinsic"] = new_cam_intrinsics
        results["img_shape"] = [x.shape[:2] for x in new_imgs]
        # Keep ego aliases consistent when present (ref_frame="ego" mode).
        if "ego2img" in results:
            results["ego2img"] = results["lidar2img"]
        if "ego2cam" in results and "lidar2cam" in results:
            results["ego2cam"] = results["lidar2cam"]
        if "ego2global" in results and "lidar2global" in results:
            results["ego2global"] = results["lidar2global"]
        return results

    def _img_transform(self, img, target_size, K=None):
        H_orig, W_orig = img.shape[:2]
        target_w, target_h = target_size

        # Calculate scaling factor to ensure image is at least target_size for cropping
        scale_w_needed = target_w / W_orig
        scale_h_needed = target_h / H_orig
        scale = max(scale_w_needed, scale_h_needed)

        # Calculate new dimensions after scaling, using math.ceil
        new_w, new_h = math.ceil(W_orig * scale), math.ceil(H_orig * scale)

        # Resize image
        img_pil = Image.fromarray(np.uint8(img))
        img_pil = img_pil.resize((new_w, new_h), Image.BILINEAR)
        img_resized_np = np.array(img_pil).astype(np.float32)

        # Calculate crop coordinates
        # Crop from top for height (保留下半部分)
        crop_y_start = max(0, new_h - target_h)
        # Center crop for width
        crop_x_start = max(0, (new_w - target_w) // 2)

        # Perform cropping
        final_img = img_resized_np[crop_y_start:crop_y_start + target_h,
                                   crop_x_start:crop_x_start + target_w]

        # Ensure the final_img has the exact target_size
        assert final_img.shape[0] == target_h and final_img.shape[1] == target_w, \
            f"Cropped image size mismatch! Expected ({target_h}, {target_w}), got {final_img.shape[:2]}"

        # Construct the transformation matrix (original image coords -> cropped image coords)
        # This matrix combines scaling and cropping (translation)
        transform_matrix = np.eye(4)
        transform_matrix[0, 0] = scale
        transform_matrix[1, 1] = scale
        transform_matrix[0, 3] = -crop_x_start # Adjust for cropping translation in x
        transform_matrix[1, 3] = -crop_y_start # Adjust for cropping translation in y

        # Update intrinsic matrix K based on scaling and cropping
        K_updated = K.copy()
        if K is not None: # K is 3x3
            K_updated[0, 0] *= scale
            K_updated[1, 1] *= scale
            K_updated[0, 2] = K_updated[0, 2] * scale - crop_x_start
            K_updated[1, 2] = K_updated[1, 2] * scale - crop_y_start

        return final_img, transform_matrix, K_updated

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f"(size={self.size})"
        return repr_str
