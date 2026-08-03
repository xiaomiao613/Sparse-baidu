"""
从百度数据集的 PKL 文件直接读取 3D GT 框，通过 KMeans 聚类生成初始 anchor。

使用示例：
    python projects/mmdet3d_plugin/datasets/baiduGT_pkl_anchor_mhr.py \
        --pkl-file tools/data/baiduGT/baidugt_train_infos.pkl \
        --num-anchor 900 \
        --detection-range 80 \
        --output data/baiduGT/baiduGT_kmeans900.npy
"""

import argparse
import pickle
import numpy as np
from sklearn.cluster import KMeans


# anchor 维度索引，与 box3d_baiduGT.py 保持一致:
#   X=0, Y=1, Z=2, L=3, W=4, H=5, SIN_YAW=6, COS_YAW=7, VX=8, VY=9, VZ=10
X, Y, Z, L, W, H, SIN_YAW, COS_YAW, VX, VY, VZ = range(11)

# pkl 中每个 box 的布局: [x, y, z, l, w, h, yaw, vx, vy, vz] (10维)
# 对应到 anchor 的 11 维，多出的是 SIN_YAW / COS_YAW 拆分
BOX_X, BOX_Y, BOX_Z = 0, 1, 2
BOX_L, BOX_W, BOX_H = 3, 4, 5


def get_kmeans_anchor(
    pkl_file,
    num_anchor=900,
    detection_range=80.0,
    output_file="baiduGT_kmeans900.npy",
    sample_ratio=1.0,
    verbose=False,
):
    with open(pkl_file, "rb") as f:
        data = pickle.load(f)

    data_infos = data["data_infos"]
    print(f"PKL 加载完成: {len(data_infos)} 个样本")

    all_boxes = []
    for info in data_infos:
        boxes = info.get("annos", {}).get("boxes", [])
        if len(boxes) > 0:
            all_boxes.append(np.array(boxes, dtype=np.float32))

    if not all_boxes:
        print("未找到任何 3D GT 框，无法聚类")
        return

    gt_boxes = np.concatenate(all_boxes, axis=0)
    print(f"原始 GT 框总数: {len(gt_boxes)}")

    distance = np.linalg.norm(gt_boxes[:, :3], axis=-1)
    gt_boxes = gt_boxes[distance <= detection_range]
    print(f"距离过滤后 (≤{detection_range}m): {len(gt_boxes)} 个框")

    valid_mask = np.all(gt_boxes[:, [BOX_L, BOX_W, BOX_H]] > 0, axis=1)
    gt_boxes = gt_boxes[valid_mask]
    print(f"尺寸有效过滤后 (l,w,h>0): {len(gt_boxes)} 个框")

    if 0 < sample_ratio < 1.0:
        sample_size = max(int(len(gt_boxes) * sample_ratio), num_anchor)
        perm = np.random.permutation(len(gt_boxes))[:sample_size]
        gt_boxes = gt_boxes[perm]
        print(f"随机采样后: {len(gt_boxes)} 个框 (ratio={sample_ratio})")

    if len(gt_boxes) < num_anchor:
        print(f"有效框数 ({len(gt_boxes)}) < num_anchor ({num_anchor})，自动调整")
        num_anchor = len(gt_boxes)
    if num_anchor == 0:
        print("无有效框可聚类，退出")
        return

    print(f"开始 KMeans 聚类 (n_clusters={num_anchor}) ...")
    clf = KMeans(n_clusters=num_anchor, random_state=0, n_init=10, verbose=verbose)
    clf.fit(gt_boxes[:, [BOX_X, BOX_Y, BOX_Z]])

    anchor = np.zeros((num_anchor, 11), dtype=np.float32)
    anchor[:, [X, Y, Z]] = clf.cluster_centers_
    anchor[:, [L, W, H]] = np.log(gt_boxes[:, [BOX_L, BOX_W, BOX_H]].mean(axis=0))
    anchor[:, COS_YAW] = 1.0

    np.save(output_file, anchor)
    print(f"Anchor 已保存: {output_file}  shape={anchor.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="从百度数据 PKL 生成 KMeans anchor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pkl-file", type=str, required=True, help="baidugt_train_infos.pkl 路径")
    parser.add_argument("--num-anchor", type=int, default=900, help="聚类中心数")
    parser.add_argument("--detection-range", type=float, default=80.0, help="最大检测距离 (米)")
    parser.add_argument("--output", type=str, default="data/baiduGT/baiduGT_kmeans900.npy", help="输出 npy 文件路径")
    parser.add_argument("--sample-ratio", type=float, default=1.0, help="采样比例 (0-1)，降低大数据聚类耗时")
    parser.add_argument("--verbose", action="store_true", help="KMeans 详细输出")
    args = parser.parse_args()

    get_kmeans_anchor(
        pkl_file=args.pkl_file,
        num_anchor=args.num_anchor,
        detection_range=args.detection_range,
        output_file=args.output,
        sample_ratio=args.sample_ratio,
        verbose=args.verbose,
    )
