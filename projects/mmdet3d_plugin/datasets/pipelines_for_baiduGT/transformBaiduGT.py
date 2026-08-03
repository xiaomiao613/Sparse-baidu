import numpy as np
import mmcv
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor





@PIPELINES.register_module()
class BaiduGTSparse4DAdaptor(object):
    def __init(self):
        pass

    def __call__(self, input_dict):
        # 优先使用语义明确的 ego* 别名（ego 模式），否则回退到历史命名
        lidar2img_list = input_dict.get("ego2img", input_dict["lidar2img"])
        lidar2cam_list = input_dict.get("ego2cam", input_dict["lidar2cam"])
        lidar2global = input_dict.get("ego2global", input_dict["lidar2global"])
        # 保留片段信息，供 InstanceBank 跨片段屏蔽使用（Collect.meta_keys 需包含 fragment_name）
        if "fragment_name" in input_dict:
            input_dict["fragment_name"] = input_dict["fragment_name"]

        input_dict["projection_mat"] = np.float32(np.stack(lidar2img_list))
        input_dict["lidar2cam"] = np.float32(np.stack(lidar2cam_list))
        # 保留 ego 命名，便于后续模块/调试直接引用
        if "ego2img" in input_dict:
            input_dict["ego2img"] = input_dict["projection_mat"]
        if "ego2cam" in input_dict:
            input_dict["ego2cam"] = input_dict["lidar2cam"]
        input_dict["image_wh"] = np.ascontiguousarray(
            np.array(input_dict["img_shape"], dtype=np.float32)[:, :2][:, ::-1]
        )
        input_dict["T_global_inv"] = np.linalg.inv(lidar2global)
        input_dict["T_global"] = lidar2global
        if "cam_intrinsic" in input_dict:
            input_dict["cam_distortion"] = np.float32(
                np.stack([
                    np.pad(
                        np.asarray(cam["D"]).flatten()[:8],  # 截断到最多8个
                        (0, 8 - len(np.asarray(cam["D"]).flatten()[:8])),  # 后面补0到8维
                        mode='constant',
                        constant_values=0.0
                    )
                    for cam in input_dict["cam_intrinsic"]
                ])
            )
            input_dict["cam_intrinsic"] = np.float32(
                np.stack([cam["K"] for cam in input_dict["cam_intrinsic"]])
            )
            # input_dict["cam_distortion"] = np.float32(
            #     np.stack([cam["D"] for cam in input_dict["cam_intrinsic"]])
            # )
            
            input_dict["focal"] = input_dict["cam_intrinsic"][..., 0, 0]
            # input_dict["focal"] = np.sqrt(
            #     np.abs(np.linalg.det(input_dict["cam_intrinsic"][:, :2, :2]))
            # )
        ##
        # K_homo = np.zeros((input_dict["cam_intrinsic"].shape[0], 4, 4), dtype=input_dict["cam_intrinsic"].dtype)
        # K_homo[:, :3, :3] = input_dict["cam_intrinsic"]
        # K_homo[:, 3, 3] = 1.0

        # # 批量矩阵乘法 (N, 4, 4)
        # projection_mat = np.matmul(K_homo, input_dict["lidar2cam"])

        # input_dict["projection_mat"] = projection_mat
        ##
        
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
            # Handle the case where gt_boxes_2d might contain empty arrays with dtype=object
            processed_boxes = []
            for b in input_dict["gt_boxes_2d"]:
                if isinstance(b, np.ndarray):
                    if b.dtype == np.object_:
                        # Handle empty object arrays by converting to appropriate dtype
                        if b.size == 0:
                            # Create empty tensor with correct shape
                            processed_boxes.append(DC(to_tensor(np.empty((0, 4), dtype=np.float32)).float()))
                        else:
                            # For non-empty object arrays, we need to handle them properly
                            # Convert to list first, then to tensor
                            processed_boxes.append(DC(to_tensor(np.array(b.tolist(), dtype=np.float32)).float()))
                    else:
                        # Normal case
                        processed_boxes.append(DC(to_tensor(b).float()))
                else:
                    # In case it's already a tensor or other type
                    processed_boxes.append(DC(to_tensor(b).float()))
            input_dict["gt_boxes_2d"] = processed_boxes
            
        if "gt_labels_2d" in input_dict:
            # Handle the case where gt_labels_2d might contain empty arrays with dtype=object
            processed_labels = []
            for l in input_dict["gt_labels_2d"]:
                if isinstance(l, np.ndarray):
                    if l.dtype == np.object_:
                        # Handle empty object arrays by converting to appropriate dtype
                        if l.size == 0:
                            # Create empty tensor with correct shape
                            processed_labels.append(DC(to_tensor(np.empty(0, dtype=np.int64)).long()))
                        else:
                            # For non-empty object arrays, convert to list first, then to tensor
                            processed_labels.append(DC(to_tensor(np.array(l.tolist(), dtype=np.int64)).long()))
                    else:
                        # Normal case
                        processed_labels.append(DC(to_tensor(l).long()))
                else:
                    # In case it's already a tensor or other type
                    processed_labels.append(DC(to_tensor(l).long()))
            input_dict["gt_labels_2d"] = processed_labels

        imgs = [img.transpose(2, 0, 1) for img in input_dict["img"]]
        imgs = np.ascontiguousarray(np.stack(imgs, axis=0))
        input_dict["img"] = DC(to_tensor(imgs), stack=True)
        return input_dict

    def limit_period(
        self, val: np.ndarray, offset: float = 0.5, period: float = np.pi
    ) -> np.ndarray:
        limited_val = val - np.floor(val / period + offset) * period
        return limited_val
