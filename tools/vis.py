from pprint import pprint
import numpy as np
import cv2
import argparse
import matplotlib.pyplot as plt
import torch
from mmcv import Config
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from mmcv.parallel import collate, scatter
from mmcv.cnn.utils.flops_counter import add_flops_counting_methods
import tqdm
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from projects.mmdet3d_plugin.datasets.utils import draw_lidar_bbox3d

color_mapping = [
    [0, 0, 0],
    [255, 179, 0],
    [128, 62, 117],
    [255, 104, 0],
    [166, 189, 215],
    [193, 0, 32],
    [206, 162, 98],
    [129, 112, 102],
    [0, 125, 52],
    [246, 118, 142],
    [0, 83, 138],
    [255, 122, 92],
    [83, 55, 122],
    [255, 142, 0],
    [179, 40, 81],
    [244, 200, 0],
    [127, 24, 13],
    [147, 170, 0],
    [89, 51, 21],
    [241, 58, 19],
    [35, 44, 22],
    [112, 224, 255],
    [70, 184, 160],
    [153, 0, 255],
    [71, 255, 0],
    [255, 0, 163],
    [255, 204, 0],
    [0, 255, 235],
    [255, 0, 235],
    [255, 0, 122],
    [255, 245, 0],
    [10, 190, 212],
    [214, 255, 0],
    [0, 204, 255],
    [20, 0, 255],
    [255, 255, 0],
    [0, 153, 255],
    [0, 255, 204],
    [41, 255, 0],
    [173, 0, 255],
    [0, 245, 255],
    [71, 0, 255],
    [0, 255, 184],
    [0, 92, 255],
    [184, 255, 0],
    [255, 214, 0],
    [25, 194, 194],
    [92, 0, 255],
    [220, 220, 220],
    [255, 9, 92],
    [112, 9, 255],
    [8, 255, 214],
    [255, 184, 6],
    [10, 255, 71],
    [255, 41, 10],
    [7, 255, 255],
    [224, 255, 8],
    [102, 8, 255],
    [255, 61, 6],
    [255, 194, 7],
    [0, 255, 20],
    [255, 8, 41],
    [255, 5, 153],
    [6, 51, 255],
    [235, 12, 255],
    [160, 150, 20],
    [0, 163, 255],
    [140, 140, 140],
    [250, 10, 15],
    [20, 255, 0],
]


def draw_bbox2d(raw_imgs, result_list):
    vis_imgs = []
    for raw_img, result in zip(raw_imgs, result_list):
        img = raw_img.copy()
        bbox2ds = result[0].detach().cpu().numpy()
        for bbox2d in bbox2ds:
            cv2.rectangle(img, (int(bbox2d[0]), int(bbox2d[1])), (int(bbox2d[2]), int(bbox2d[3])), (0, 255, 0), 1)
        vis_imgs.append(img)
    # num_imgs = len(vis_imgs)
    # if num_imgs < 4 or num_imgs % 2 != 0:
    #     vis_imgs = np.concatenate(vis_imgs, axis=1)
    # else:
    #     vis_imgs = np.concatenate([
    #         np.concatenate(vis_imgs[:num_imgs//2], axis=1),
    #         np.concatenate(vis_imgs[num_imgs//2:], axis=1)
    #     ], axis=0)
    return vis_imgs

def vertical_concat_center(img1, img2):
    h1, w1, _ = img1.shape
    h2, w2, _ = img2.shape

    # 创建一个空白画布
    new_img = np.zeros((h1 + h2, w1, 3), dtype=img1.dtype)

    # 上面放 img1
    new_img[:h1, :, :] = img1

    # 计算 img2 的水平起始位置，让它居中
    start_x = (w1 - w2) // 2
    new_img[h1:h1 + h2, start_x:start_x + w2, :] = img2

    return new_img


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize groundtruth and results')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file path')
    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    # Base Config
    gpu_id = 0
    # checkpoint = "work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_v4/latest.pth"
    # cfg = Config.fromfile(f"projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_v4.py")
    
    checkpoint = args.checkpoint
    cfg = Config.fromfile(args.config)
    
    # Build Model
    model = build_detector(cfg.model)
    model = model.cuda(gpu_id)
    # _ = model.load_state_dict(torch.load(checkpoint)["state_dict"], strict=False)
    pretrained = torch.load(checkpoint)["state_dict"]
    model_dict = model.state_dict()
    matched = {k: v for k, v in pretrained.items() 
            if k in model_dict and v.shape == model_dict[k].shape}
    model.load_state_dict(matched, strict=False)
    model = model.eval()
    assert model.use_deformable_func, "Please compile deformable aggregation first !!!"
    
    
    model.head.instance_bank.reset()
    
    img_norm_mean = np.array(cfg.img_norm_cfg["mean"])
    img_norm_std = np.array(cfg.img_norm_cfg["std"])

    # Build Dataloader and Get the Test Data Sample
    dataset = build_dataset(cfg.data.val)
    # dataset = build_dataset(cfg.data.train)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
    )
    
    for i, data in enumerate(tqdm.tqdm(dataloader)):
        # print(data)
        # data = collate([data], samples_per_gpu=1)
        data = scatter(data, [gpu_id])[0]
        
        
        raw_imgs = data["img"][0].permute(0, 2, 3, 1).cpu().numpy()
        raw_imgs = raw_imgs * img_norm_std + img_norm_mean
        
        # Forward Image Encoder (Backbone and Neck)
        if hasattr(model, "bbox2d_branch"):
            feature_maps, bbox2ds = model.extract_feat(data["img"], False, True, metas=data)
        else:
            feature_maps = model.extract_feat(data["img"], metas=data)
        

        # Forward Sparse4D Decoder Layers  
        model_outs = model.head(feature_maps, data)
        
        # Anchor Visualization
        
        anchor = model.head.decoder.decode_box(model.head.instance_bank.history_anchor[0])
        # anchor_img = draw_lidar_bbox3d(anchor[::5], raw_imgs, data["projection_mat"][0])
        # anchor_img = draw_lidar_bbox3d(anchor, raw_imgs, data["projection_mat"][0])

        # cv2.imwrite("anchor_img.jpg", anchor_img)

        # Detection Results Visualization
        pred_bbox3d = model.head.decoder.decode_box(model_outs["prediction"][-1][0])
        confidence = model_outs["classification"][-1].max(dim=-1)[0][0].sigmoid()
        instance_id = model_outs['instance_id'][0]
        mask = confidence > 0.35
        num_det = mask.sum()

        instance_colors = [tuple(color_mapping[id % len(color_mapping)]) for id in instance_id[mask]]
        
        result_list = model.bbox2d_branch.get_bboxes(*bbox2ds)
        img_bbox2d = draw_bbox2d(raw_imgs, result_list)

        print(pred_bbox3d[mask])
        img = draw_lidar_bbox3d(
            torch.cat([pred_bbox3d[mask], anchor[mask]]),
            img_bbox2d, data["projection_mat"][0],
            color=instance_colors + [(255, 0, 0)] * num_det
        )
        # img = draw_lidar_bbox3d(
        #     pred_bbox3d[mask],
        #     img_bbox2d, data["projection_mat"][0],
        #     color=instance_colors
        # )
        # torch.set_printoptions(precision=6, sci_mode=False)
        # print("pred_bbox3d[mask]", pred_bbox3d[mask])
        # print(pred_bbox3d[mask].shape)
        # print("anchor[mask]", anchor[mask])
        # print(anchor[mask].shape)
        # print("gt_bboxes_3d", data["gt_bboxes_3d"])
        # raise
        # print("test", model.head.instance_bank.anchor[mask])

        # cv2.imwrite("vis/"+str(i)+"_final.jpg", img)
        
        cv2.imwrite("vis/"+str(i)+"_final.jpg", img)
        raise

if __name__ == '__main__':
    main()
    
