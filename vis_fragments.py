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
from torch.utils.data import Subset#
import cv2
## base config
gpu_id = 1
# config = "baiduGT_intrinsic_limit"
# config = "henet_sparse4d"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V"
config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT"
# checkpoint = "/xiaotong/Sparse4D/work_dirs/baiduGT_intrinsic_limit/latest.pth"
# checkpoint = "/xiaotong/Sparse4D/work_dirs/henet_sparse4d/latest.pth"
#checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V/iter_38892.pth"
checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/iter_27375.pth"
cfg = Config.fromfile(f"projects/configs/{config}.py")
img_norm_mean = np.array(cfg.img_norm_cfg["mean"])
img_norm_std = np.array(cfg.img_norm_cfg["std"])


## build model
model = build_detector(cfg.model)
model = model.cuda(gpu_id)
_ = model.load_state_dict(torch.load(checkpoint)["state_dict"], strict=False)
model = model.eval()
# assert model.use_deformable_func, "Please compile deformable aggregation first !!!"


# cross and complex road index 1187  2970  4167 3830
## build dataloader
dataset = build_dataset(cfg.data.val)
start = 0  # 起始索引
max_vis_samples = 16000  # 最多可视化的样本数

total_samples = len(dataset)
if start >= total_samples:
    raise ValueError(
        f"Start index {start} is out of range for dataset of size {total_samples}"
    )

end = total_samples if max_vis_samples is None else min(total_samples, start + max_vis_samples)
subset_indices = list(range(start, end))
if not subset_indices:
    raise ValueError("No samples selected for visualization. Check start/max_vis settings.")

print(f"Visualizing {len(subset_indices)} samples (dataset size={total_samples}, start={start}).")

dataset = Subset(dataset, subset_indices)
dataloader = build_dataloader(
    dataset,
    samples_per_gpu=1,
    workers_per_gpu=0,
    dist=False,
    shuffle=False,
)

for data_idx, data in enumerate(dataloader):
    idx = subset_indices[data_idx]
    print(f"current img is {idx}")
    data = scatter(data, [gpu_id])[0]





    # --- Anchor Visualization ---
    raw_imgs = data["img"][0].permute(0, 2, 3, 1).cpu().numpy()
    raw_imgs = raw_imgs * img_norm_std + img_norm_mean
    anchor = model.head.decoder.decode_box(model.head.instance_bank.anchor)
    #
    new_imgs = []
    for i in range(raw_imgs.shape[0]):
        img_data_copy = raw_imgs[i].copy()
        
        K_copy = data["cam_intrinsic"][0][i].cpu().numpy().copy()  # 相机内参副本
        D_copy = data["cam_distortion"][0][i].cpu().numpy().copy()  # 畸变参数副本
        
        # 保持相机内参不变
        newK_copy = K_copy.copy()
        
        # 去畸变
        undistorted = cv2.undistort(img_data_copy, K_copy, D_copy, None, newK_copy)
        
        new_imgs.append(undistorted)
    new_imgs = np.stack(new_imgs, axis=0)
    #
    
    # img_anchor = draw_lidar_bbox3d(
    #     anchor[::5], new_imgs,
    #     data["lidar2cam"][0], data["cam_intrinsic"][0]
    # )
    # os.makedirs("mydistvis", exist_ok=True)
    # plt.imsave(f"mydistvis/anchor{idx}.png", img_anchor.astype(np.uint8))
    # print(f"Saved anchor visualization -> step_1_anchor{idx}.png")


    ## Forward Image Encoder
    feature_maps = model.extract_feat(data["img"], metas=data)
    # if model.use_deformable_func:
        # print("Feature map format for deformable aggregation: (flatten feature maps, feature size, start inidces).")
        # print(f"N_camera = {feature_maps[1].shape[0]}")
        # print(f"N_scale= {feature_maps[1].shape[1]}\n")
        # print(f"Multi-camera multi-scale feature maps: {feature_maps[0].shape}\n")
        # print("Size of all feature maps: ")
        # pprint(feature_maps[1].tolist())
        # print("\nStart indices of all feature maps:")
        # pprint(feature_maps[2].tolist())


    ## Forward Sparse4D Decoder Layers
    model.head.instance_bank.reset()
    model_outs = model.head(feature_maps, data)
    print("Output Keys:", model_outs.keys())


    # --- Detection Results Visualization ---
    pred_bbox3d = model.head.decoder.decode_box(model_outs["prediction"][-1][0])
    confidence = model_outs["classification"][-1].max(dim=-1)[0][0].sigmoid()
    mask = confidence > 0.33
    num_det = mask.sum()
    
    img_det = draw_lidar_bbox3d(
        torch.cat([data["gt_bboxes_3d"][0], pred_bbox3d[mask]] ),#anchor[mask], 
        # pred_bbox3d[mask],
        new_imgs,
        data["lidar2cam"][0], data["cam_intrinsic"][0],
        color=[(0, 0, 255)] * data["gt_bboxes_3d"][0].shape[0] + [(0, 255, 0)] * num_det# +  [(255, 0, 0)] * num_det
    )# + [(0, 0, 255)] * data["gt_bboxes_3d"][0].shape[0]
    os.makedirs("mydistvis_oldtct", exist_ok=True)
    plt.imsave(f"mydistvis_oldtct/detection{idx}.png", img_det.astype(np.uint8))
    print(f"Saved detection visualization -> step_2_detection{idx}.png")


    # # --- Temporal Instance Visualization ---
    # data_next = next(data_iter)
    # data_next = scatter(data_next, [gpu_id])[0]
    # raw_imgs_next = data_next["img"][0].permute(0, 2, 3, 1).cpu().numpy()
    # raw_imgs_next = raw_imgs_next * img_norm_std + img_norm_mean

    # temporal_anchor = model.head.decoder.decode_box(model.head.instance_bank.cached_anchor[0])
    # print(f"time interval: {(data_next['timestamp'] - data['timestamp']).tolist()[0]:.4f} s.")
    # mask = model.head.instance_bank.confidence[0] > 0.35

    # img_temporal = draw_lidar_bbox3d(
    #     temporal_anchor[mask],
    #     # raw_imgs_next,
    #     new_imgs,
    #     data["lidar2cam"][0], data["cam_intrinsic"][0]
    # )
    # os.makedirs("mydistvis", exist_ok=True)
    # plt.imsave(f"mydistvis/temporal{idx}.png", img_temporal.astype(np.uint8))
    # print(f"Saved temporal visualization -> step_3_temporal{idx}.png")
