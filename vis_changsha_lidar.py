import warnings
warnings.filterwarnings('ignore')
import os
cwd = os.getcwd()
if cwd.endswith("tutorial"):
    os.chdir("../")

from pprint import pprint
import numpy as np
import matplotlib.pyplot as plt
import torch
from mmcv import Config
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from mmcv.parallel import scatter
from mmcv.cnn.utils.flops_counter import add_flops_counting_methods

from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from projects.mmdet3d_plugin.datasets.utils_for_undist_7cam import draw_lidar_bbox3d
from torch.utils.data import Subset
import cv2
import copy

import json
from pyquaternion import Quaternion


def quat_pos_to_matrix(pose_7):
    """[x, y, z, qx, qy, qz, qw] -> 4x4 变换矩阵 (dst <- src)."""
    tx, ty, tz, qx, qy, qz, qw = pose_7
    q = Quaternion(qw, qx, qy, qz)
    R = q.rotation_matrix
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return T


def create_sample_from_camera_params():
    """直接从相机参数构造新样本 (LiDAR 基准版本)"""

    # 加载相机参数
    with open('/xiaotong/Sparse4D_2D/version2/changsha_cam_new.json', 'r') as f:
        camera_params = json.load(f)

    # 相机名称到索引的映射（按照原始样本的顺序）
    cam_name_to_idx = {
        'CAM_BACK': 0,
        'CAM_BACK_LEFT': 1,
        'CAM_BACK_RIGHT': 2,
        'CAM_FRONT': 3,
        'CAM_FRONT_LEFT': 4,
        'CAM_FRONT_LONG': 5,
        'CAM_FRONT_RIGHT': 6
    }

    # 初始化参数列表
    cam_intrinsic = []
    lidar2img = []
    lidar2cam = []
    img_filenames = []

    # 按原始顺序处理相机
    ordered_cameras = []
    for cam_info in camera_params["camera_sensor_infos"]:
        cam_name = cam_info["name"]
        if cam_name in cam_name_to_idx:
            ordered_cameras.append((cam_name_to_idx[cam_name], cam_info))

    # 按索引排序确保顺序正确
    ordered_cameras.sort(key=lambda x: x[0])

    for idx, cam_info in ordered_cameras:
        cam_name = cam_info["name"]

        # 构造图像文件名（基于相机名称）——和 vis_changsha 保持一致风格，路径你可随时改
        img_filename = f'/defaultShare/wangbin/bev/1023_changsha/{cam_name}/frame_000001.png'
        #img_filename = f'/xiaotong/Sparse4D/data/baiduGT/1023_collection/changsha/{cam_name}/frame_000001.png'
        img_filenames.append(img_filename)

        # 内参矩阵 K
        K = np.array([
            [cam_info["fx"], 0, cam_info["cx"]],
            [0, cam_info["fy"], cam_info["cy"]],
            [0, 0, 1]
        ], dtype=np.float32)

        # 畸变系数 D
        D = np.array(cam_info["dist_coeffs"], dtype=np.float32)

        cam_intrinsic.append({'K': K, 'D': D})

        # 旧行为(ego版)是读 sensor2ego 再取逆; 这里改为严格使用 to_lidar_main:
        #   to_lidar_main: lidar_main <- cam (L <- C)
        #   反过来得到 lidar2cam: cam <- lidar_main (C <- L)
        to_lidar_main = cam_info["to_lidar_main"]
        T_L_C = quat_pos_to_matrix(to_lidar_main)   # lidar <- cam
        lidar2cam_matrix = np.linalg.inv(T_L_C)     # cam <- lidar
        lidar2cam.append(lidar2cam_matrix)

        # 计算 lidar2img = K @ [I|0] @ lidar2cam
        projection_matrix_3x4 = np.zeros((3, 4), dtype=np.float32)
        projection_matrix_3x4[:3, :3] = K

        lidar2img_3x4 = projection_matrix_3x4 @ lidar2cam_matrix

        # 转换为4x4齐次坐标矩阵
        lidar2img_matrix = np.eye(4, dtype=np.float32)
        lidar2img_matrix[:3, :] = lidar2img_3x4
        lidar2img.append(lidar2img_matrix)

    # 构造完整的样本
    new_sample = {
        'timestamp': 0.0,
        'img_filename': img_filenames,
        'lidar2global': np.eye(4, dtype=np.float32),
        'lidar2img': lidar2img,
        'cam_intrinsic': cam_intrinsic,
        'lidar2cam': lidar2cam
    }

    return new_sample


from mmdet.datasets.pipelines import Compose
test_pipeline_cfg = [
    dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
    dict(type="ResizeCropImage", size=(704, 256)),  # 使用中心裁剪版本
    dict(type="NormalizeMultiviewImage",
         mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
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


## base config

gpu_id = 2  # 手动指定 GPU id

# 显存优化选项
max_frames = None    # 可设为整数限制最大帧数，比如 50；None 表示不限制

# 这里你可以像 vis_changsha 一样随时改 config/ckpt
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT"
#config = "sparse4dv3_main"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_6V_cam2ego"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704"
config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_depth_7V_nuScenseOnly"
checkpoint = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_depth_7V_nuScenseOnly/iter_68280.pth"
#checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4d/sparse4dv3_r50.pth"
#checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V/iter_48615.pth"
#checkpoint = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V/before_depth_branch/iter_291690.pth"

cfg = Config.fromfile(f"projects/configs/{config}.py")
cfg.model['head']['deformable_model']['num_cams'] = 7

img_norm_mean = np.array(cfg.img_norm_cfg["mean"])
img_norm_std = np.array(cfg.img_norm_cfg["std"])


## build model
model = build_detector(cfg.model)
model = model.cuda(gpu_id)
_ = model.load_state_dict(torch.load(checkpoint)["state_dict"], strict=False)

model = model.eval()


# 基础样本与帧时序设置
base_sample = create_sample_from_camera_params()
base_timestamp = float(base_sample["timestamp"])
frame_interval_ms = 1000.0 / 22.0  # 22 FPS -> 每帧间隔（毫秒）


frame_iter = range(16000) if max_frames is None else range(max_frames)
for idx in frame_iter:
    print(f"[LiDAR] current img is {idx}")

    current_sample = copy.deepcopy(base_sample)
    current_sample["img_filename"] = [
        path.replace("frame_000001", f"frame_{idx+1:06d}")
        for path in current_sample["img_filename"]
    ]

    data = test_pipeline(current_sample)
    keys_to_batch = ["timestamp", "projection_mat", "cam_distortion", "lidar2cam", "image_wh", "cam_intrinsic"]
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

    data = scatter(data, [gpu_id])[0]

    data["img"] = data["img"].unsqueeze(0)

    raw_imgs = data["img"][0].permute(0, 2, 3, 1).detach().cpu().numpy()
    raw_imgs = raw_imgs * img_norm_std + img_norm_mean

    new_imgs = []
    for i in range(raw_imgs.shape[0]):
        img_data_copy = raw_imgs[i].copy()

        K_copy = data["cam_intrinsic"][0][i].cpu().numpy().copy()
        D_copy = data["cam_distortion"][0][i].cpu().numpy().copy()

        newK_copy = K_copy.copy()

        undistorted = cv2.undistort(img_data_copy, K_copy, D_copy, None, newK_copy)

        new_imgs.append(undistorted)
    new_imgs = np.stack(new_imgs, axis=0)

    feature_maps = model.extract_feat(data["img"], metas=data)

    model.head.instance_bank.reset()
    model_outs = model.head(feature_maps, data)

    pred_bbox3d = model.head.decoder.decode_box(model_outs["prediction"][-1][0])
    confidence = model_outs["classification"][-1].max(dim=-1)[0][0].sigmoid()
    mask = confidence > 0.33
    num_det = mask.sum()

    img_det = draw_lidar_bbox3d(
        pred_bbox3d[mask],
        new_imgs,
        data["lidar2cam"][0],
        data["cam_intrinsic"][0],
        color=[(0, 255, 0)] * num_det
    )
    os.makedirs("/xiaotong/Sparse4D_2D/version2/vis_output/7V_changsha_lidar", exist_ok=True)
    out_path = f"/xiaotong/Sparse4D_2D/version2/vis_output/7V_changsha_lidar/detection_lidar_{idx}.png"
    plt.imsave(out_path, img_det.astype(np.uint8))
    print(f"[LiDAR] Saved detection visualization -> {out_path}")

    del data, feature_maps, model_outs, pred_bbox3d, confidence, mask, num_det, img_det, raw_imgs, new_imgs
    torch.cuda.empty_cache()

