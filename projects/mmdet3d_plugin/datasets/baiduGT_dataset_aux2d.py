import math
import os
from os import path as osp
import cv2
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch.utils.data import Dataset
import pyquaternion
from nuscenes.utils.data_classes import Box as NuScenesBox
from nuscenes.eval.detection.config import config_factory as det_configs
from nuscenes.eval.common.config import config_factory as track_configs

import mmcv
from mmcv.utils import print_log
from mmdet.datasets import DATASETS
from mmdet.datasets.pipelines import Compose
import csv
import json

from sklearn.cluster import KMeans
from projects.mmdet3d_plugin.core.box3d_baiduGT import (
    X, Y, Z, W, L, H, COS_YAW
)


# 2D到3D类别映射
CLASS_MAPPING_2D_TO_3D = {
    "person": "person",
    "tricycle": "no_motor_bike",
    "bicycle": "no_motor_bike",
    "motorcycle": "no_motor_bike",
    "bicyclist": "rider",
    "motorcyclist": "rider",
    "tricyclist": "rider",
    "car": "car",
    "van": "car",
    "bus": "bus",
    "truck": "truck",
    "traffic_cone": "traffic_cone",
    "engineering_truck": "engineering_truck",
}

DEFAULT_CAM_LIST_9V = [
    "cam0",
    "cam1",
    "cam3",
    "cam8",
    "cam9",
    "cam10",
    "cam11",
    "cam12",
    "cam13",
]

DEFAULT_CAM_LIST_6V = ["cam0", "cam1", "cam8", "cam9", "cam10", "cam11"]


def _pose_vec_to_mat(vec):
    """7D pose [tx,ty,tz,qx,qy,qz,qw] -> 4x4 matrix (target <- source)."""
    vec = np.asarray(vec, dtype=np.float32).flatten()
    if vec.size != 7:
        raise ValueError(f"expect 7D pose [tx,ty,tz,qx,qy,qz,qw], got len={vec.size}")
    tx, ty, tz, qx, qy, qz, qw = vec.tolist()
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = pyquaternion.Quaternion(qw, qx, qy, qz).rotation_matrix
    T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return T


def _invert_T(T):
    """Invert a rigid 4x4 transform."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=T.dtype)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv



def parse_xml_2d_bbox(xml_file_path):
    """
    解析XML文件，提取2D边界框和类别

    Args:
        xml_file_path: XML文件路径

    Returns:
        list of dict: 每个dict包含 'name', 'bbox' [xmin, ymin, xmax, ymax], 'score'
    """
    if not osp.exists(xml_file_path):
        return []

    try:
        tree = ET.parse(xml_file_path)
        root = tree.getroot()

        annotations = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            bndbox = obj.find('bndbox')

            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            # 可选的score字段
            score_elem = bndbox.find('score')
            score = float(score_elem.text) if score_elem is not None else 1.0

            annotations.append({
                'name': name,
                'bbox': [xmin, ymin, xmax, ymax],
                'score': score
            })

        return annotations
    except Exception as e:
        print(f"❌ 解析XML文件失败 {xml_file_path}: {e}")
        return []


def visualize_dataset_sample(index, dataset_obj, output_path=None):
    """
    可视化数据集加载的图片和2D标注（原始分辨率）

    用于验证图片和标注的对齐关系

    Args:
        index: 样本索引
        dataset_obj: BaiduGT_Aux2dDataset实例
        output_path: 输出路径（可选，为None则不保存）
    """
    try:
        import cv2
        import numpy as np

        # 获取样本数据
        info = dataset_obj.data_infos[index]
        processed_timestamp = info['processed_timestamp']
        fragment_path = info['fragment_path']

        cam_list = ['cam0', 'cam1', 'cam3', 'cam8', 'cam9', 'cam10', 'cam11', 'cam12', 'cam13']

        # 获取标注信息
        anns_results = dataset_obj.get_ann_info(index)
        gt_boxes_2d = anns_results.get('gt_boxes_2d', [])
        gt_labels_2d = anns_results.get('gt_labels_2d', [])
        ori_img_sizes = anns_results.get('ori_img_sizes', [])

        print(f"\n{'='*60}")
        print(f"📊 数据集可视化 - 样本 {index}")
        print(f"{'='*60}")

        vis_imgs = []

        for cam_idx, cam_id in enumerate(cam_list):
            # 读取原始图片
            img_path = osp.join(fragment_path, f'frames/{processed_timestamp}/images/{cam_id}/cam.jpg')

            if not osp.exists(img_path):
                print(f"⚠️  图片文件不存在: {img_path}")
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️  无法读取图片: {img_path}")
                continue

            img_h, img_w = img.shape[:2]

            # 获取该相机的bbox和labels
            boxes = gt_boxes_2d[cam_idx] if cam_idx < len(gt_boxes_2d) else np.empty((0, 4))
            labels = gt_labels_2d[cam_idx] if cam_idx < len(gt_labels_2d) else np.empty(0)

            # 绘制bbox
            if len(boxes) > 0:
                for bbox, label in zip(boxes, labels):
                    x1, y1, x2, y2 = bbox.astype(int)
                    # 绘制矩形框
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # 获取类别名称
                    if label < len(dataset_obj.CLASSES):
                        class_name = dataset_obj.CLASSES[int(label)]
                        cv2.putText(img, class_name, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 添加相机ID标签
            cv2.putText(img, f"{cam_id} ({img_w}x{img_h})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            # 缩小图片以便显示为9宫格（保持比例）
            target_h, target_w = 360, 640
            scale = min(target_w/img_w, target_h/img_h)
            resized_w = int(img_w * scale)
            resized_h = int(img_h * scale)
            img_resized = cv2.resize(img, (resized_w, resized_h))

            # 添加到列表
            vis_imgs.append(img_resized)

            print(f"   {cam_id}: {len(boxes)}个bbox, 原始分辨率{img_w}×{img_h}")

        # 创建9宫格
        if len(vis_imgs) == 9:
            # 填充到统一大小
            target_h, target_w = 360, 640
            padded_imgs = []
            for img in vis_imgs:
                h, w = img.shape[:2]
                padded = np.ones((target_h, target_w, 3), dtype=np.uint8) * 255
                y_offset = (target_h - h) // 2
                x_offset = (target_w - w) // 2
                padded[y_offset:y_offset+h, x_offset:x_offset+w] = img
                padded_imgs.append(padded)

            # 拼接成3×3网格
            row1 = np.hstack([padded_imgs[0], padded_imgs[1], padded_imgs[2]])
            row2 = np.hstack([padded_imgs[3], padded_imgs[4], padded_imgs[5]])
            row3 = np.hstack([padded_imgs[6], padded_imgs[7], padded_imgs[8]])
            stitched = np.vstack([row1, row2, row3])

            # 保存或显示
            if output_path:
                cv2.imwrite(output_path, stitched)
                print(f"\n✅ 可视化已保存到: {output_path}")
            else:
                print(f"\n✅ 可视化完成（未保存）")

            return stitched
        else:
            print(f"⚠️  未能加载9个相机的图片，实际加载: {len(vis_imgs)}个")
            return None

    except Exception as e:
        print(f"❌ 可视化失败: {e}")
        import traceback
        traceback.print_exc()
        return None


@DATASETS.register_module()
class BaiduGT_Dataset(Dataset):
    DefaultAttribute = {
        "car": "vehicle.parked",
        "pedestrian": "pedestrian.moving",
        "trailer": "vehicle.parked",
        "truck": "vehicle.parked",
        "bus": "vehicle.moving",
        "motorcycle": "cycle.without_rider",
        "construction_vehicle": "vehicle.parked",
        "bicycle": "cycle.without_rider",
        "barrier": "",
        "traffic_cone": "",
    }
    ErrNameMapping = {
        "trans_err": "mATE",
        "scale_err": "mASE",
        "orient_err": "mAOE",
        "vel_err": "mAVE",
        "attr_err": "mAAE",
    }

    CLASSES = (
        "traffic_cone",
        "crash_barrel",
        "water_horse",
        "road_pile",
        "person",
        "no_motor_bike",
        "rider",
        "car",
        "bus",
        "truck",
        "engineering_truck",
    )
    ID_COLOR_MAP = [
        (59, 59, 238),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 255, 255),
        (0, 127, 255),
        (71, 130, 255),
        (127, 127, 0),
        (112, 128, 144),
    ]

    def __init__(
        self,
        sanity_check=None,
        ann_file=None,
        data_base_path="/defaultShare/default_group/human_factor_data/ground_truth_baidu",
        fragments="data/baiduGT/fragments.txt",
        pipeline=None,
        classes=None,
        load_interval=1,
        with_velocity=True,
        velocity_mode="as_is",
        ref_frame="ego",
        cam_list=None,
        modality=None,
        test_mode=False,
        det3d_eval_version="detection_cvpr_2019",
        track3d_eval_version="tracking_nips_2019",
        version="v1.0-trainval",
        use_valid_flag=False,
        # 可视化阈值
        vis_score_threshold=0.25,
        data_aug_conf=None,
        with_seq_flag=True,
        sequences_split_num=16,
        keep_consistent_seq_aug=True,
        tracking=False,
        tracking_threshold=0.2,
    ):
        self.sanity_check = sanity_check
        self.version = version
        self.load_interval = load_interval
        self.use_valid_flag = use_valid_flag
        self.data_base_path = data_base_path
        self.ann_file = ann_file

        if ref_frame not in ("ego", "lidar"):
            raise ValueError(f"Unsupported ref_frame='{ref_frame}', expected 'ego' or 'lidar'.")
        self.ref_frame = ref_frame

        if velocity_mode not in ("as_is", "absolute", "relative"):
            raise ValueError(
                f"Unsupported velocity_mode='{velocity_mode}', expected 'as_is'/'absolute'/'relative'."
            )
        self.velocity_mode = velocity_mode

        self.cam_list = list(cam_list) if cam_list is not None else list(DEFAULT_CAM_LIST_9V)

        self.test_mode = test_mode
        self.modality = modality
        self.box_mode_3d = 0

        if classes is not None:
            self.CLASSES = classes
        self.cat2id = {name: i for i, name in enumerate(self.CLASSES)}
        self.all_fragment_camera_configs = {}
        self.fragment_plate = {}
        self.fragment_lidar_to_ego = {}
        self._fragment_lidar_to_ego_mat = {}
        self._nuscenes_frag_to_indices = {}
        self._nuscenes_index_to_pos = {}
        self.data_infos = []

        if self.ann_file is not None:
            self._load_annotations_from_pkl(self.ann_file)
        else:
            # Load fragments from file (legacy non-PKL path).
            if isinstance(fragments, str) and fragments.endswith(".txt"):
                self.fragments = self._load_fragments_from_file(fragments)
            elif isinstance(fragments, list):
                self.fragments = fragments
            else:
                self.fragments = self._load_fragments_from_file()
            self._load_all_fragment_data()

        if self.sanity_check is not None:
            self.data_infos = self.data_infos[sanity_check[0]:sanity_check[1]]

        super().__init__()

        if pipeline is not None:
            self.pipeline = Compose(pipeline)

        self.with_velocity = with_velocity
        self.det3d_eval_version = det3d_eval_version
        self.det3d_eval_configs = det_configs(self.det3d_eval_version)
        self.track3d_eval_version = track3d_eval_version
        self.track3d_eval_configs = track_configs(self.track3d_eval_version)
        if self.modality is None:
            self.modality = dict(
                use_camera=True,
                use_lidar=True,
                use_radar=False,
                use_map=False,
                use_external=False,
            )
        self.vis_score_threshold = vis_score_threshold

        self.data_aug_conf = data_aug_conf
        self.tracking = tracking
        self.tracking_threshold = tracking_threshold
        self.sequences_split_num = sequences_split_num
        self.keep_consistent_seq_aug = keep_consistent_seq_aug
        self.current_aug = None
        self.last_id = None
        if with_seq_flag:
            self._set_sequence_group_flag()

    def _load_fragments_from_file(self, fragments_file_path=None):
        """Load fragments list from fragments.txt file"""
        if fragments_file_path is None:
            fragments_file = osp.join(self.data_base_path, 'fragments.txt')
        else:
            fragments_file = fragments_file_path

        fragments = []

        if not osp.exists(fragments_file):
            print(f"⚠️ 未找到片段列表文件: {fragments_file}")
            return fragments

        try:
            with open(fragments_file, 'r', encoding='utf-8') as f:
                for line in f:
                    fragment_name = line.strip()
                    if fragment_name and not fragment_name.startswith('#'):
                        fragments.append(fragment_name)
            print(f"✅ 从 {fragments_file} 加载 {len(fragments)} 个片段")
        except Exception as e:
            print(f"❌ 读取片段列表文件失败 {fragments_file}: {e}")

        return fragments

    def _load_annotations_from_pkl(self, ann_file):
        """Load BaiduGT-style PKL (dict with `data_infos`, `fragment_*` mappings)."""
        pkl_data = mmcv.load(ann_file)
        if not isinstance(pkl_data, dict) or "data_infos" not in pkl_data:
            raise ValueError(
                f"Unsupported ann_file='{ann_file}': expect dict with key `data_infos`."
            )

        meta = pkl_data.get("metadata", {}) or {}
        meta_ref = meta.get("ref_frame", None)
        if meta_ref is not None and meta_ref != self.ref_frame:
            raise ValueError(
                f"ann_file ref_frame='{meta_ref}' != dataset ref_frame='{self.ref_frame}'. "
                f"Please regenerate PKL with ref_frame='{self.ref_frame}'."
            )

        meta_cams = meta.get("cam_list", None)
        if meta_cams is not None:
            missing = [c for c in self.cam_list if c not in meta_cams]
            if missing:
                print_log(
                    f"[BaiduGT] WARN: requested cam_list has cams not in PKL metadata: {missing}. "
                    f"PKL cams={meta_cams}",
                    logger="root",
                )

        self.data_infos = list(pkl_data.get("data_infos", []) or [])
        self.all_fragment_camera_configs = dict(
            pkl_data.get("fragment_camera_configs", {}) or {}
        )
        self.fragment_plate = dict(pkl_data.get("fragment_plate", {}) or {})
        self.fragment_lidar_to_ego = dict(pkl_data.get("fragment_lidar_to_ego", {}) or {})
        self.fragments = list(self.fragment_plate.keys())

        # Ensure order.
        self.data_infos = list(sorted(self.data_infos, key=lambda e: e.get("timestamp", 0)))

        # Cache lidar->ego matrices (ego <- lidar_main).
        if self.ref_frame == "ego":
            for frag, vec in self.fragment_lidar_to_ego.items():
                try:
                    self._fragment_lidar_to_ego_mat[frag] = _pose_vec_to_mat(vec)
                except Exception:
                    continue

        # Build a small index for nuScenes fragments (for pose-diff ego-velocity estimation).
        self._nuscenes_frag_to_indices = {}
        self._nuscenes_index_to_pos = {}
        for idx, info in enumerate(self.data_infos):
            frag = info.get("fragment_name")
            if frag and self.fragment_plate.get(frag) == "nuScenes":
                self._nuscenes_frag_to_indices.setdefault(frag, []).append(idx)
        for frag, idxs in self._nuscenes_frag_to_indices.items():
            idxs.sort(key=lambda i: self.data_infos[i].get("timestamp", 0))
            for pos, i in enumerate(idxs):
                self._nuscenes_index_to_pos[i] = (frag, pos)

    def _load_all_fragment_data(self):
        valid_data_infos = []
        for fragment_name in self.fragments:
            fragment_path = osp.join(self.data_base_path, fragment_name)
            config_file_path = osp.join(fragment_path, 'car_config.txt')
            ann_file_path = osp.join(fragment_path, 'labeled.txt')

            # Load camera configs for the current fragment
            fragment_camera_configs = self._load_fragment_camera_configs(config_file_path)
            self.all_fragment_camera_configs[fragment_name] = fragment_camera_configs

            # Load annotations for the current fragment
            fragment_data_list = self._load_fragment_annotations(ann_file_path, fragment_path, fragment_name)
            
            # 过滤掉缺失时间戳文件的样本
            valid_fragment_data_list = []
            for data_info in fragment_data_list:
                processed_timestamp = data_info['processed_timestamp']
                # 检查至少一个相机的图像文件是否存在
                cam_list = ['cam0', 'cam1', 'cam3', 'cam8', 'cam9', 'cam10', 'cam11', 'cam12', 'cam13']
                image_exists = False
                for cam_id in cam_list:
                    image_path = osp.join(fragment_path, f'frames/{processed_timestamp}/images/{cam_id}/cam.jpg')
                    if osp.exists(image_path):
                        image_exists = True
                        break
                
                if image_exists:
                    valid_fragment_data_list.append(data_info)
                else:
                    print(f"⚠️ 时间戳 {processed_timestamp} 缺失所有相机图像，跳过该样本")
            
            valid_data_infos.extend(valid_fragment_data_list)

        self.data_infos = valid_data_infos
        # Sort data_infos by timestamp after loading all fragments
        self.data_infos = list(sorted(self.data_infos, key=lambda e: e["timestamp"]))

    def __len__(self):
        return len(self.data_infos)

    def _load_fragment_camera_configs(self, config_file_path):
        camera_configs = {}
        if not osp.exists(config_file_path):
            print(f"⚠️ 未找到相机配置文件: {config_file_path}")
            return camera_configs

        try:
            with open(config_file_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)

            for sensor in config_data.get('sensors', []):
                if sensor.get('type') == 'pinhole_camera':
                    topic = sensor.get('topic')
                    if topic and '/video' in topic:
                        cam_id_str = topic.split('/video')[1].split('/')[0]
                        cam_id = f"cam{cam_id_str}"

                        extrinsic = sensor.get('extrinsic', {}).get('to_lidar_main')
                        intrinsic_K = sensor.get('intrinsic', {}).get('K')
                        intrinsic_D = sensor.get('intrinsic', {}).get('D')

                        if extrinsic and intrinsic_K and intrinsic_D:
                            camera_configs[cam_id] = {
                                'extrinsic': np.array(extrinsic, dtype=np.float32),
                                'K': np.array(intrinsic_K, dtype=np.float32),
                                'D': np.array(intrinsic_D, dtype=np.float32),
                            }
        except Exception as e:
            print(f"❌ 解析相机配置文件失败 {config_file_path}: {e}")

        return camera_configs

    def _load_fragment_annotations(self, ann_file_path, fragment_path, fragment_name):
        data_list = []
        base_json_path = osp.join(fragment_path, '3D_OD/lidar')

        if osp.exists(ann_file_path):
            with open(ann_file_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter='\t')
                headers = next(reader)

                header_to_idx = {h: i for i, h in enumerate(headers)}
                has_pre_extra = 'pre_extra' in header_to_idx

                for row in reader:
                    record = {}
                    if 'timestamp' in header_to_idx:
                        ts_str = row[header_to_idx['timestamp']].strip()
                        record['timestamp'] = int(ts_str) if ts_str else 0
                    if 'datasetId' in header_to_idx:
                        ds_str = row[header_to_idx['datasetId']].strip()
                        record['datasetId'] = int(ds_str) if ds_str else 0
                    if 'argType' in header_to_idx:
                        at_str = row[header_to_idx['argType']].strip()
                        record['argType'] = int(at_str) if at_str else 0

                    raw_timestamp = record.get('timestamp', 0)
                    processed_timestamp = raw_timestamp // 1000
                    record['processed_timestamp'] = processed_timestamp
                    record['fragment_name'] = fragment_name
                    record['fragment_path'] = fragment_path

                    boxes = []
                    names = []
                    track_ids = []
                    scores = []

                    if has_pre_extra:
                        pre_extra_raw = row[header_to_idx['pre_extra']].strip()
                        if pre_extra_raw:
                            try:
                                pre_extra = json.loads(pre_extra_raw)
                                if isinstance(pre_extra, dict) and 'label' in pre_extra:
                                    annotations = pre_extra.get('label', {}).get('3D', []) or []
                                elif isinstance(pre_extra, dict) and 'annotations' in pre_extra:
                                    annotations = pre_extra.get('annotations', []) or []
                                elif isinstance(pre_extra, list):
                                    annotations = pre_extra
                                else:
                                    annotations = []

                                for obj in annotations:
                                    pos = obj.get('position', {})
                                    size = obj.get('size', {})
                                    rot_dict = obj.get('rotation', {})
                                    attr = obj.get('attribute', {})

                                    x = pos.get('x', 0.0)
                                    y = pos.get('y', 0.0)
                                    z = pos.get('z', 0.0)

                                    l, w, h = float(size[0]), float(size[1]), float(size[2])

                                    rot = rot_dict.get('phi', 0.0)

                                    cls_name = attr.get('type', obj.get('type'))
                                    track_id = attr.get('id')

                                    velocity_val = attr.get('velocity')

                                    vx = velocity_val * np.cos(rot)
                                    vy = velocity_val * np.sin(rot)
                                    vz = 0.0

                                    score = obj.get('score')

                                    box = [
                                        x, y, z,
                                        l, w, h,
                                        rot,
                                        vx, vy, vz,
                                    ]
                                    boxes.append(box)
                                    names.append(cls_name)
                                    track_ids.append(track_id)
                                    scores.append(score)
                            except Exception as e:
                                print(f"❌ 解析 pre_extra 失败 (ts={processed_timestamp}): {e}")

                    record['annos'] = {
                        'boxes': boxes,
                        'names': names,
                        'track_ids': track_ids,
                        'scores': scores,
                    }

                    try:
                        json_file = osp.join(base_json_path, f"{processed_timestamp}.json")
                        if osp.exists(json_file):
                            with open(json_file, 'r', encoding='utf-8') as jf:
                                json_data = json.load(jf)
                            od_data = json_data.get("3d_od", {})
                            lidar_pose = od_data.get("lidar_pose", None)
                            if lidar_pose and len(lidar_pose) == 7:
                                record['lidar_pose'] = lidar_pose
                    except Exception as e:
                        print(f"⚠️ 读取 lidar_pose 失败 ts={processed_timestamp}: {e}")

                    data_list.append(record)

            return data_list

        # 若 txt 不存在，则遍历 JSON 文件读取
        json_files = []
        if osp.isdir(base_json_path):
            for fn in os.listdir(base_json_path):
                if fn.endswith('.json'):
                    json_files.append(osp.join(base_json_path, fn))
        json_files.sort()

        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as jf:
                    json_data = json.load(jf)

                od_data = json_data.get("3d_od", {})
                annotations = od_data.get("annotations", [])
                frame_timestamp = od_data.get("frame_timestamp", None)

                record = {}
                processed_timestamp = int(frame_timestamp)

                record['timestamp'] = processed_timestamp*1000
                record['processed_timestamp'] = processed_timestamp
                record['fragment_name'] = fragment_name
                record['fragment_path'] = fragment_path

                boxes = []
                names = []
                track_ids = []
                scores = []

                for obj in annotations:
                    loc = obj.get("location", {})
                    rot = obj.get("rotation", {}).get("yaw", 0.0)
                    size = obj.get("size", {})
                    cls_name = obj.get("type")
                    track_id = obj.get("track_id", -1)
                    score = obj.get("score_3d", 1.0)
                    velocity = obj.get("velocity", {})
                    vx = velocity.get("vx", 0.0)
                    vy = velocity.get("vy", 0.0)
                    vz = velocity.get("vz", 0.0)

                    box = [
                        loc.get("x", 0.0),
                        loc.get("y", 0.0),
                        loc.get("z", 0.0),
                        size.get("l", 0.0),
                        size.get("w", 0.0),
                        size.get("h", 0.0),
                        rot,
                        vx, vy, vz,
                    ]
                    boxes.append(box)
                    names.append(cls_name)
                    track_ids.append(track_id)
                    scores.append(score)

                record['annos'] = {
                    'boxes': boxes,
                    'names': names,
                    'track_ids': track_ids,
                    'scores': scores,
                }

                lidar_pose = od_data.get("lidar_pose", None)
                if lidar_pose and len(lidar_pose) == 7:
                    record['lidar_pose'] = lidar_pose

                data_list.append(record)
            except Exception as e:
                print(f"❌ 解析 JSON 失败 {json_file}: {e}")

        return data_list

    def _set_sequence_group_flag(self):
        """Set each sequence to be a different group"""
        res = []

        fragment_to_sequence_id = {}
        curr_sequence_id = 0

        for idx in range(len(self.data_infos)):
            fragment_name = self.data_infos[idx]['fragment_name']
            if fragment_name not in fragment_to_sequence_id:
                fragment_to_sequence_id[fragment_name] = curr_sequence_id
                curr_sequence_id += 1
            res.append(fragment_to_sequence_id[fragment_name])

        self.flag = np.array(res, dtype=np.int64)

        if self.sequences_split_num != 1:
            if self.sequences_split_num == "all":
                self.flag = np.array(
                    range(len(self.data_infos)), dtype=np.int64
                )
            else:
                bin_counts = np.bincount(self.flag)
                new_flags = []
                curr_new_flag = 0
                for curr_flag in range(len(bin_counts)):
                    curr_sequence_length = np.array(
                        list(
                            range(
                                0,
                                bin_counts[curr_flag],
                                math.ceil(
                                    bin_counts[curr_flag]
                                    / self.sequences_split_num
                                ),
                            )
                        )
                        + [bin_counts[curr_flag]]
                    )

                    for sub_seq_idx in (
                        curr_sequence_length[1:] - curr_sequence_length[:-1]
                    ):
                        for _ in range(sub_seq_idx):
                            new_flags.append(curr_new_flag)
                        curr_new_flag += 1

                assert len(new_flags) == len(self.flag)

                try:
                    assert (
                        len(np.bincount(new_flags))
                        == len(np.bincount(self.flag)) * self.sequences_split_num
                    )
                except AssertionError:
                    # 对于小数据集（如测试集），序列分割可能失败
                    # 在这种情况下，保持原始标志
                    print(f"⚠️ Warning: sequences_split_num={self.sequences_split_num} split failed for small dataset, keeping original flags")
                    return

                self.flag = np.array(new_flags, dtype=np.int64)

    def get_augmentation(self):
        if self.data_aug_conf is None:
            return None
        H, W = self.data_aug_conf["H"], self.data_aug_conf["W"]
        fH, fW = self.data_aug_conf["final_dim"]
        if not self.test_mode:
            resize = np.random.uniform(*self.data_aug_conf["resize_lim"])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = (
                int(
                    (1 - np.random.uniform(*self.data_aug_conf["bot_pct_lim"]))
                    * newH
                )
                - fH
            )
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            if self.data_aug_conf["rand_flip"] and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.data_aug_conf["rot_lim"])
            rotate_3d = np.random.uniform(*self.data_aug_conf["rot3d_range"])
        else:
            resize = max(fH / H, fW / W)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = (
                int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH)
                - fH
            )
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            rotate = 0
            rotate_3d = 0
        aug_config = {
            "resize": resize,
            "resize_dims": resize_dims,
            "crop": crop,
            "flip": flip,
            "rotate": rotate,
            "rotate_3d": rotate_3d,
        }
        return aug_config

    # ===================== Evaluation =====================创建评估的格式继承nuscene的评估格式还在测试（test）

    def evaluate(
        self,
        results,
        metric=None,
        logger=None,
        jsonfile_prefix=None,
        result_names=["img_bbox"],
        show=False,
        out_dir=None,
        pipeline=None,
    ):
        """Evaluate detection results directly in the local coordinate frame.

        Both model predictions and GT annotations are in the same local
        coordinate system (ego or lidar), so we compare them directly
        without any global coordinate conversion.

        Computes:
          - Per-class AP at distance thresholds [0.5, 1.0, 2.0, 4.0] m
          - mAP: mean of per-class AP **only over classes with GT > 0**
          - TP errors (matched at 2.0 m): mATE, mASE, mAOE, mAVE (same class filter)
          - NDS (nuScenes Detection Score, without mAAE)

        Classes with **zero GT** in the whole val set are skipped: no per-class
        metrics in ``detail``, and they do not enter mAP / global TP means.
        """
        dist_thresholds = [0.5, 1.0, 2.0, 4.0]
        # TP匹配的距离阈值
        tp_dist_th = 2.0
        detail = dict()
        metric_prefix = "BaiduGT_3D"

        raw_results = results
        if results and isinstance(results[0], dict) and "img_bbox" in results[0]:
            raw_results = [r["img_bbox"] for r in results]

        num_classes = len(self.CLASSES)
        gt_count_per_class = np.zeros(num_classes, dtype=np.int64)
        for sample_id in range(len(self.data_infos)):
            ann = self.get_ann_info(sample_id)
            labels = ann["gt_labels_3d"]
            for cls_idx in range(num_classes):
                gt_count_per_class[cls_idx] += int(np.sum(labels == cls_idx))

        classes_with_gt = [
            self.CLASSES[i] for i in range(num_classes) if gt_count_per_class[i] > 0
        ]
        detail[f"{metric_prefix}/num_classes_evaluated"] = int(len(classes_with_gt))
        detail[f"{metric_prefix}/num_classes_skipped_no_gt"] = int(
            num_classes - len(classes_with_gt)
        )

        per_class_ap = {}
        per_class_tp_errors = {}

        print_log("Evaluating BaiduGT detection (local frame) ...", logger=logger)
        if classes_with_gt:
            print_log(
                f"参与评估的类别 (GT>0): {len(classes_with_gt)}/{num_classes}",
                logger=logger,
            )
        skipped = [self.CLASSES[i] for i in range(num_classes) if gt_count_per_class[i] == 0]
        if skipped:
            print_log(
                f"跳过 (全集无GT): {', '.join(skipped)}",
                logger=logger,
            )

        for cls_idx, cls_name in enumerate(self.CLASSES):
            if gt_count_per_class[cls_idx] == 0:
                continue

            gt_boxes_all = []
            pred_centers_all = []
            pred_scores_all = []
            pred_fullboxes_all = []

            for sample_id in range(len(self.data_infos)):
                ann = self.get_ann_info(sample_id)
                gt_mask = ann["gt_labels_3d"] == cls_idx
                gt_boxes = ann["gt_bboxes_3d"][gt_mask]
                gt_boxes_all.append(gt_boxes)

                if sample_id < len(raw_results):
                    det = raw_results[sample_id]
                    pred_labels = det["labels_3d"].numpy()
                    pred_scores = det["scores_3d"].numpy()
                    pred_box3d = det["boxes_3d"]

                    if hasattr(pred_box3d, "gravity_center"):
                        pred_xyz = pred_box3d.gravity_center.numpy()
                        pred_full = pred_box3d.tensor.numpy()
                    else:
                        pred_full = pred_box3d.numpy()
                        pred_xyz = pred_full[..., :3]

                    cls_mask = pred_labels == cls_idx
                    pred_centers_all.append(pred_xyz[cls_mask, :2])
                    pred_scores_all.append(pred_scores[cls_mask])
                    pred_fullboxes_all.append(pred_full[cls_mask])
                else:
                    pred_centers_all.append(np.zeros((0, 2), dtype=np.float32))
                    pred_scores_all.append(np.zeros(0, dtype=np.float32))
                    pred_fullboxes_all.append(np.zeros((0, 10), dtype=np.float32))

            aps_for_cls = []
            for dist_th in dist_thresholds:
                ap = _compute_center_distance_ap(
                    gt_boxes_all, pred_centers_all, pred_scores_all, dist_th
                )
                aps_for_cls.append(ap)
                detail[f"{metric_prefix}/{cls_name}_AP_dist_{dist_th}"] = float(f"{ap:.4f}")
            per_class_ap[cls_name] = aps_for_cls

            tp_errs = _compute_tp_errors(
                gt_boxes_all, pred_fullboxes_all, pred_scores_all, dist_th=tp_dist_th
            )
            per_class_tp_errors[cls_name] = tp_errs
            for err_key, err_val in tp_errs.items():
                if not np.isnan(err_val):
                    detail[f"{metric_prefix}/{cls_name}_{err_key}"] = float(f"{err_val:.4f}")

        # ---- Aggregate metrics (only classes with GT) ----
        mean_aps = []
        for cls_name in classes_with_gt:
            aps = per_class_ap[cls_name]
            mean_aps.append(float(np.mean(aps)) if aps else 0.0)
        if mean_aps:
            mAP = float(np.mean(mean_aps))
        else:
            mAP = 0.0
            print_log("⚠️ 验证集所有类别 GT 均为 0，mAP 记为 0", logger=logger)
        detail[f"{metric_prefix}/mAP"] = float(f"{mAP:.4f}")

        tp_metric_keys = ["trans_err", "scale_err", "orient_err", "vel_err"]
        tp_metric_display = {
            "trans_err": "mATE",
            "scale_err": "mASE",
            "orient_err": "mAOE",
            "vel_err": "mAVE",
        }
        mean_tp = {}
        for key in tp_metric_keys:
            vals = [
                per_class_tp_errors[c][key]
                for c in classes_with_gt
                if c in per_class_tp_errors and not np.isnan(per_class_tp_errors[c][key])
            ]
            mean_tp[key] = float(np.mean(vals)) if vals else float("nan")
            if not np.isnan(mean_tp[key]):
                detail[f"{metric_prefix}/{tp_metric_display[key]}"] = float(f"{mean_tp[key]:.4f}")

        # NDS: adapted from nuScenes (without mAAE since BaiduGT has no attributes)
        #   NDS = (1/9) * [5*mAP + sum_over_4_TP_metrics(max(1 - err, 0))]
        #NDS是nuScenes的评估指标，但是百度数据没有属性标注，所以无法计算mAAE
        tp_scores = []
        for key in tp_metric_keys:
            if not np.isnan(mean_tp[key]):
                tp_scores.append(max(1.0 - mean_tp[key], 0.0))
            else:
                tp_scores.append(0.0)
        nds = (5.0 * mAP + sum(tp_scores)) / (5.0 + len(tp_metric_keys))
        detail[f"{metric_prefix}/NDS"] = float(f"{nds:.4f}")

        # ---- Pretty-print ----
        print_log(f"\n{'='*90}", logger=logger)
        print_log("BaiduGT Detection Evaluation Results", logger=logger)
        print_log(f"{'='*90}", logger=logger)

        # AP table
        print_log(
            f"{'Class':<20s} | "
            + " | ".join([f"d={d}" for d in dist_thresholds])
            + " | Mean",
            logger=logger,
        )
        print_log("-" * 90, logger=logger)
        for cls_name in self.CLASSES:
            if cls_name not in per_class_ap:
                print_log(f"{cls_name:<20s} | (skip: 0 GT in val)", logger=logger)
                continue
            aps = per_class_ap[cls_name]
            cls_mean = float(np.mean(aps)) if aps else 0.0
            line = f"{cls_name:<20s} | " + " | ".join([f"{a:.4f}" for a in aps]) + f" | {cls_mean:.4f}"
            print_log(line, logger=logger)
        print_log("-" * 90, logger=logger)
        print_log(
            f"{'mAP':<20s} | (mean over {len(classes_with_gt)} classes w/ GT) | {mAP:.4f}",
            logger=logger,
        )

        # TP errors table
        print_log(f"\n{'='*90}", logger=logger)
        print_log(
            f"{'Class':<20s} | {'ATE':>8s} | {'ASE':>8s} | {'AOE':>8s} | {'AVE':>8s}",
            logger=logger,
        )
        print_log("-" * 66, logger=logger)
        for cls_name in self.CLASSES:
            if cls_name not in per_class_tp_errors:
                print_log(f"{cls_name:<20s} | (skip: 0 GT)", logger=logger)
                continue
            errs = per_class_tp_errors[cls_name]
            cols = []
            for key in tp_metric_keys:
                v = errs[key]
                cols.append(f"{v:8.4f}" if not np.isnan(v) else f"{'n/a':>8s}")
            print_log(f"{cls_name:<20s} | " + " | ".join(cols), logger=logger)
        print_log("-" * 66, logger=logger)
        mean_cols = []
        for key in tp_metric_keys:
            v = mean_tp[key]
            mean_cols.append(f"{v:8.4f}" if not np.isnan(v) else f"{'n/a':>8s}")
        print_log(
            f"{'Mean':<20s} | "
            + " | ".join(mean_cols)
            + f"  (over {len(classes_with_gt)} classes w/ GT)",
            logger=logger,
        )

        # Summary
        print_log(f"\n{'='*90}", logger=logger)
        summary_parts = [f"mAP: {mAP:.4f} ({len(classes_with_gt)} cls)"]
        for key in tp_metric_keys:
            name = tp_metric_display[key]
            v = mean_tp[key]
            summary_parts.append(f"{name}: {v:.4f}" if not np.isnan(v) else f"{name}: n/a")
        summary_parts.append(f"NDS: {nds:.4f}")
        print_log("  |  ".join(summary_parts), logger=logger)
        print_log(f"{'='*90}\n", logger=logger)

        if jsonfile_prefix is not None:
            mmcv.mkdir_or_exist(jsonfile_prefix)
            summary_path = osp.join(jsonfile_prefix, "metrics_summary.json")
            mmcv.dump(detail, summary_path)
            print_log(f"Metrics saved to {summary_path}", logger=logger)

        if show or out_dir:
            self.show(results, save_dir=out_dir, show=show, pipeline=pipeline)

        return detail

    def show(self, results, save_dir=None, show=False, pipeline=None):
        from .utils import draw_lidar_bbox3d_on_img, draw_lidar_bbox3d_on_bev

        save_dir = "./" if save_dir is None else save_dir
        save_dir = os.path.join(save_dir, "visual")
        print_log(os.path.abspath(save_dir))
        pipeline = Compose(pipeline)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        videoWriter = None

        for i, result in enumerate(results):
            if "img_bbox" in result.keys():
                result = result["img_bbox"]
            data_info = pipeline(self.get_data_info(i))
            imgs = []

            raw_imgs = data_info["img"]
            lidar2img = data_info["img_metas"].data["lidar2img"]
            # 可视化阈值
            pred_bboxes_3d = result["boxes_3d"][
                result["scores_3d"] > self.vis_score_threshold
            ]
            if "instance_ids" in result and self.tracking:
                color = []
                for id in result["instance_ids"].cpu().numpy().tolist():
                    color.append(
                        self.ID_COLOR_MAP[int(id % len(self.ID_COLOR_MAP))]
                    )
            elif "labels_3d" in result:
                color = []
                for id in result["labels_3d"].cpu().numpy().tolist():
                    color.append(self.ID_COLOR_MAP[id % len(self.ID_COLOR_MAP)])
            else:
                color = (255, 0, 0)

            for j, img_origin in enumerate(raw_imgs):
                img = img_origin.copy()
                if len(pred_bboxes_3d) != 0:
                    img = draw_lidar_bbox3d_on_img(
                        pred_bboxes_3d,
                        img,
                        lidar2img[j],
                        img_metas=None,
                        color=color,
                        thickness=3,
                    )
                imgs.append(img)

            num_cams = len(imgs)
            cam_names = list(self.cam_list)[:num_cams]
            for j, name in enumerate(cam_names):
                imgs[j] = cv2.rectangle(
                    imgs[j], (0, 0), (440, 80),
                    color=(255, 255, 255), thickness=-1,
                )
                w, h = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 2, 2)[0]
                text_x = int(220 - w / 2)
                text_y = int(40 + h / 2)
                imgs[j] = cv2.putText(
                    imgs[j], name, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 2, cv2.LINE_AA,
                )

            target_h = min(img.shape[0] for img in imgs)
            target_w = min(img.shape[1] for img in imgs)
            imgs = [
                cv2.resize(img, (target_w, target_h))
                if img.shape[0] != target_h or img.shape[1] != target_w
                else img
                for img in imgs
            ]

            if num_cams >= 6:
                half = num_cams // 2
                row1 = np.concatenate(imgs[:half], axis=1)
                row2 = np.concatenate(imgs[half:2 * half], axis=1)
                image = np.concatenate([row1, row2], axis=0)
            else:
                image = np.concatenate(imgs, axis=1)

            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(save_dir, f"{i}.jpg"), image)
            if videoWriter is None:
                videoWriter = cv2.VideoWriter(
                    os.path.join(save_dir, "video.avi"),
                    fourcc, 7, image.shape[:2][::-1],
                )
            videoWriter.write(image)
        if videoWriter is not None:
            videoWriter.release()
    # ===================== Evaluation_end =====================
    def __getitem__(self, idx):
        if isinstance(idx, dict):
            aug_config = idx["aug_config"]
            idx = idx["idx"]
        else:
            aug_config = self.get_augmentation()
        data = self.get_data_info(idx)
        data["aug_config"] = aug_config
        data = self.pipeline(data)

        # ========== 第一个样本九宫格可视化保存 ==========
        # 在训练第一个样本时，生成并保存**训练中实际使用的**图片和标注的对齐九宫格
        # 关键：img和bbox都已经过数据增强管道处理，所以能真实反映训练时的对齐关系
        # if idx == 0:
        #     print(f"\n{'='*80}")
        #     print(f"🔍 训练数据对齐验证和可视化 (第一个样本)")
        #     print(f"{'='*80}")

        #     try:
        #         import cv2
        #         import numpy as np
        #
        #         cam_list = ['cam0', 'cam1', 'cam3', 'cam8', 'cam9', 'cam10', 'cam11', 'cam12', 'cam13']
        #
        #         # 获取管道处理后的img和标注
        #         img_data = data.get('img')
        #         gt_boxes_2d_list = data.get('gt_boxes_2d', [])
        #         gt_labels_2d_list = data.get('gt_labels_2d', [])

        #         # 提取img张量（处理DataContainer）
        #         if hasattr(img_data, 'data'):
        #             img_tensor = img_data.data
        #         else:
        #             img_tensor = img_data
        #
        #         if isinstance(img_tensor, list) and len(img_tensor) > 0:
        #             img_tensor = img_tensor[0]
        #
        #         # 确保shape是[9, 3, H, W]
        #         if img_tensor.dim() == 4 and img_tensor.shape[0] == 1:
        #             img_tensor = img_tensor.squeeze(0)
        #
        #         print(f"\n✅ 管道处理后数据结构:")
        #         print(f"   图片shape: {img_tensor.shape}")  # [9, 3, 256, 704]
        #         print(f"   gt_boxes_2d数量: {len(gt_boxes_2d_list)}")
        #         print(f"   gt_labels_2d数量: {len(gt_labels_2d_list)}")
        #
        #         print(f"\n📷 各相机标注情况:")
        #
        #         # 生成9个相机的可视化（使用管道处理后的img和bbox）
        #         vis_imgs = []
        #         total_bboxes = 0
        #
        #         # 定义反归一化参数（与配置文件保持一致）
        #         img_norm_mean = np.array([123.675, 116.28, 103.53])  # BGR顺序
        #         img_norm_std = np.array([58.395, 57.12, 57.375])
        #
        #         for cam_idx, cam_id in enumerate(cam_list):
        #             # 获取该相机的处理后图片 [3, 256, 704]
        #             img_cam = img_tensor[cam_idx]  # [3, H, W]
        #
        #             # 转为numpy [H, W, 3]
        #             img_np = img_cam.permute(1, 2, 0).cpu().numpy()
        #
        #             # 反归一化：pixel = (normalized_pixel * std) + mean
        #             # 图片通道顺序是BGR（来自OpenCV读取）
        #             img_denorm = img_np * img_norm_std + img_norm_mean
        #             img_denorm = np.clip(img_denorm, 0, 255).astype(np.uint8)
        #
        #             # 图片已经是BGR格式，直接使用
        #             # 确保数组内存连续，避免cv2.rectangle()报错
        #             img_vis = np.ascontiguousarray(img_denorm)
        #
        #             # 获取该相机的bbox和label
        #             boxes_container = gt_boxes_2d_list[cam_idx] if cam_idx < len(gt_boxes_2d_list) else None
        #             labels_container = gt_labels_2d_list[cam_idx] if cam_idx < len(gt_labels_2d_list) else None
        #
        #             # 提取boxes数据
        #             boxes = None
        #             if boxes_container is not None:
        #                 if hasattr(boxes_container, 'data'):
        #                     boxes_data = boxes_container.data
        #                     if isinstance(boxes_data, list) and len(boxes_data) > 0:
        #                         if isinstance(boxes_data[0], list):
        #                             boxes = boxes_data[0][0] if len(boxes_data[0]) > 0 else boxes_data[0]
        #                         else:
        #                             boxes = boxes_data[0]
        #                     else:
        #                         boxes = boxes_data
        #                 else:
        #                     boxes = boxes_container
        #
        #             # 提取labels数据
        #             labels = None
        #             if labels_container is not None:
        #                 if hasattr(labels_container, 'data'):
        #                     labels_data = labels_container.data
        #                     if isinstance(labels_data, list) and len(labels_data) > 0:
        #                         if isinstance(labels_data[0], list):
        #                             labels = labels_data[0][0] if len(labels_data[0]) > 0 else labels_data[0]
        #                         else:
        #                             labels = labels_data[0]
        #                     else:
        #                         labels = labels_data
        #                 else:
        #                     labels = labels_container
        #
        #             # 转为numpy
        #             if isinstance(boxes, torch.Tensor):
        #                 boxes = boxes.cpu().numpy()
        #             if isinstance(labels, torch.Tensor):
        #                 labels = labels.cpu().numpy()
        #
        #             num_boxes = len(boxes) if boxes is not None and len(boxes) > 0 else 0
        #             total_bboxes += num_boxes
        #
        #             # 绘制bbox到处理后的图片上（坐标在704×256空间）
        #             if num_boxes > 0:
        #                 for bbox, label in zip(boxes, labels):
        #                     x1, y1, x2, y2 = bbox.astype(int)
        #                     # 确保坐标在图片范围内
        #                     x1 = max(0, min(x1, 703))
        #                     y1 = max(0, min(y1, 255))
        #                     x2 = max(0, min(x2, 703))
        #                     y2 = max(0, min(y2, 255))
        #
        #                     # 绘制矩形框（绿色）
        #                     cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        #
        #                     # 绘制类别标签
        #                     if int(label) < len(self.CLASSES):
        #                         class_name = self.CLASSES[int(label)]
        #                         cv2.putText(img_vis, class_name, (x1, max(5, y1-5)),
        #                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        #
        #             # 缩放到统一大小用于9宫格
        #             target_h, target_w = 360, 640
        #             img_resized = cv2.resize(img_vis, (target_w, target_h))
        #
        #             # 添加相机名称标签
        #             cv2.putText(img_resized, f"{cam_id}", (10, 30),
        #                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        #
        #             vis_imgs.append(img_resized)
        #             print(f"   {cam_id:6s}: {num_boxes:3d}个bbox | 输入分辨率: 256×704")
        #
        #         # # 创建9宫格
        #         # row1 = np.hstack([vis_imgs[0], vis_imgs[1], vis_imgs[2]])
        #         # row2 = np.hstack([vis_imgs[3], vis_imgs[4], vis_imgs[5]])
        #         # row3 = np.hstack([vis_imgs[6], vis_imgs[7], vis_imgs[8]])
        #         # stitched = np.vstack([row1, row2, row3])
        #
        #         # # 保存到指定目录
        #         # output_dir = '/xiaotong/Sparse4D_2D/version2/ai/1112'
        #         # os.makedirs(output_dir, exist_ok=True)
        #         # save_path = osp.join(output_dir, f'visualization_2d_bbox_sample_0.png')
        #         # cv2.imwrite(save_path, stitched)
        #         # print(f"\n✅ 九宫格可视化已保存到: {save_path}")
        #
        #         # print(f"\n📊 统计信息:")
        #         # print(f"   总bbox数量: {total_bboxes}")
        #         # print(f"   处理状态: ✅ 训练数据对齐验证完成")
        #         # print(f"   结论: 网络接收到的图片和标注完全对齐，可以安全训练")
        #         # print(f"\n{'='*80}\n")
        #
        #     except Exception as e:
        #         print(f"\n⚠️ 可视化验证过程出错: {e}")
        #         import traceback
        #         traceback.print_exc()

        return data

    def get_cat_ids(self, idx):
        info = self.data_infos[idx]
        if self.use_valid_flag:
            mask = info["valid_flag"]
            gt_names = set(info["gt_names"][mask])
        else:
            gt_names = set(info["gt_names"])

        cat_ids = []
        for name in gt_names:
            if name in self.CLASSES:
                cat_ids.append(self.cat2id[name])
        return cat_ids

    def get_data_info(self, index):
        info = self.data_infos[index]
        processed_timestamp = info["processed_timestamp"]
        fragment_name = info["fragment_name"]
        fragment_path = info["fragment_path"]

        lidar_path = osp.join(
            fragment_path,
            f"frames/{processed_timestamp}/pointclouds/lidar_main/{processed_timestamp}.pcd",
        )

        image_paths = [
            osp.join(fragment_path, f"frames/{processed_timestamp}/images/{cam_id}/cam.jpg")
            for cam_id in self.cam_list
        ]

        input_dict = dict(
            sample_idx=str(processed_timestamp),
            pts_filename=lidar_path,
            sweeps=[],
            timestamp=info["timestamp"] / 1e6,
            processed_timestamp=processed_timestamp,
            img_filename=image_paths,
            fragment_name=fragment_name,
        )

        # lidar pose (global <- lidar_main)
        lidar2global = np.eye(4, dtype=np.float32)
        lidar_pose = info.get("lidar_pose", None)
        if isinstance(lidar_pose, (list, tuple, np.ndarray)) and len(lidar_pose) == 7:
            lidar2global = _pose_vec_to_mat(lidar_pose)

        # ref_frame: lidar or ego
        if self.ref_frame == "ego":
            lidar2ego = self._fragment_lidar_to_ego_mat.get(fragment_name, None)
            if lidar2ego is None:
                vec = self.fragment_lidar_to_ego.get(fragment_name, None)
                if vec is not None:
                    lidar2ego = _pose_vec_to_mat(vec)
                    self._fragment_lidar_to_ego_mat[fragment_name] = lidar2ego
            if lidar2ego is None:
                raise KeyError(f"missing fragment_lidar_to_ego for fragment={fragment_name}")

            ego2global = lidar2global @ _invert_T(lidar2ego)
            input_dict["lidar2ego"] = lidar2ego
            input_dict["points_ref_frame"] = "ego"
            input_dict["ego2global"] = ego2global
            input_dict["lidar2global"] = ego2global  # keep backward-compatible naming
        else:
            input_dict["lidar2global"] = lidar2global

        if self.modality["use_camera"]:
            ref2img_rts = []
            cam_intrinsic = []
            ref2cam_rts = []

            current_fragment_camera_configs = self.all_fragment_camera_configs.get(
                fragment_name, info.get("camera_configs", {})
            )

            for cam_id in self.cam_list:
                cam_cfg = current_fragment_camera_configs.get(cam_id, None)
                if cam_cfg is None:
                    cam_intrinsic.append({"K": np.eye(3, dtype=np.float32), "D": np.zeros(5, dtype=np.float32)})
                    ref2cam_rts.append(np.eye(4, dtype=np.float32))
                    ref2img_rts.append(np.eye(4, dtype=np.float32))
                    continue

                cam2ref = _pose_vec_to_mat(cam_cfg["extrinsic"])
                ref2cam = _invert_T(cam2ref)
                K = np.asarray(cam_cfg["K"], dtype=np.float32)
                D = np.asarray(cam_cfg["D"], dtype=np.float32)

                viewpad = np.eye(4, dtype=np.float32)
                viewpad[: K.shape[0], : K.shape[1]] = K
                ref2img = viewpad @ ref2cam

                cam_intrinsic.append({"K": K, "D": D})
                ref2cam_rts.append(ref2cam.astype(np.float32, copy=False))
                ref2img_rts.append(ref2img.astype(np.float32, copy=False))

            input_dict.update(
                dict(
                    lidar2img=ref2img_rts,
                    cam_intrinsic=cam_intrinsic,
                    lidar2cam=ref2cam_rts,
                )
            )
            if self.ref_frame == "ego":
                input_dict["ego2img"] = ref2img_rts
                input_dict["ego2cam"] = ref2cam_rts

        annos = self.get_ann_info(index)
        input_dict.update(annos)

        return input_dict

    def _estimate_ego_velocity_global_from_pose(self, index, max_dt=2.0):
        """Fallback: estimate ego velocity in global frame from lidar_pose finite-difference."""
        if index not in self._nuscenes_index_to_pos:
            return None
        frag, pos = self._nuscenes_index_to_pos[index]
        idxs = self._nuscenes_frag_to_indices.get(frag, None)
        if not idxs:
            return None

        cur = self.data_infos[index]
        lidar_pose = cur.get("lidar_pose", None)
        if not isinstance(lidar_pose, (list, tuple, np.ndarray)) or len(lidar_pose) != 7:
            return None
        t_cur = np.asarray(lidar_pose[:3], dtype=np.float32)
        ts_cur = float(cur.get("timestamp", 0.0))

        candidates = []

        def _try(other_index, forward):
            other = self.data_infos[other_index]
            lp = other.get("lidar_pose", None)
            if not isinstance(lp, (list, tuple, np.ndarray)) or len(lp) != 7:
                return
            t_other = np.asarray(lp[:3], dtype=np.float32)
            ts_other = float(other.get("timestamp", 0.0))
            dt = (ts_other - ts_cur) / 1e6 if forward else (ts_cur - ts_other) / 1e6
            if dt <= 1e-6 or dt > max_dt:
                return
            v = (t_other - t_cur) / dt if forward else (t_cur - t_other) / dt
            candidates.append((dt, v))

        if pos > 0:
            _try(idxs[pos - 1], forward=False)
        if pos + 1 < len(idxs):
            _try(idxs[pos + 1], forward=True)

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1].astype(np.float32, copy=False)

    def _ego_velocity_in_ref_frame(self, index, info):
        """Get ego/platform velocity expressed in current ref_frame (ego/lidar).

        NOTE: We intentionally do NOT use `info["lidar_velocity"]` here.
        Reason: `3d_od.lidar_velocity` is in global frame; to avoid semantic confusion,
        we fall back to pose finite-difference only.
        """
        v_global = self._estimate_ego_velocity_global_from_pose(index)
        if v_global is None or not np.all(np.isfinite(v_global)):
            return np.zeros((3,), dtype=np.float32)

        lidar_pose = info.get("lidar_pose", None)
        if not isinstance(lidar_pose, (list, tuple, np.ndarray)) or len(lidar_pose) != 7:
            return np.zeros((3,), dtype=np.float32)
        R_gl = pyquaternion.Quaternion(lidar_pose[6], lidar_pose[3], lidar_pose[4], lidar_pose[5]).rotation_matrix
        v_lidar = (R_gl.T @ v_global.reshape(3, 1)).reshape(3)

        if self.ref_frame == "ego":
            frag = info.get("fragment_name", None)
            lidar2ego = self._fragment_lidar_to_ego_mat.get(frag, None)
            if lidar2ego is None:
                return np.zeros((3,), dtype=np.float32)
            R_le = lidar2ego[:3, :3]
            v_ref = (R_le @ v_lidar.reshape(3, 1)).reshape(3)
            return v_ref.astype(np.float32, copy=False)

        return v_lidar.astype(np.float32, copy=False)

    def get_ann_info(self, index):
        info = self.data_infos[index]

        if len(info['annos']['boxes']) == 0:
            gt_bboxes_3d = np.zeros((0, 10), dtype=np.float32)
        else:
            gt_bboxes_3d = np.array(info['annos']['boxes'], dtype=np.float32)
        gt_names_3d = info['annos']['names']
        gt_track_ids = info['annos']['track_ids']

        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat in self.CLASSES:
                gt_labels_3d.append(self.CLASSES.index(cat))
            else:
                gt_labels_3d.append(-1)
        gt_labels_3d = np.array(gt_labels_3d)

        # Normalize velocity semantic for mixed training:
        # - Baidu fragments: velocity is already relative-to-ego in ref_frame.
        # - nuScenes fragments (plate=="nuScenes"): velocity is absolute; convert to relative if requested.
        if (
            self.velocity_mode == "relative"
            and gt_bboxes_3d.shape[0] > 0
            and info.get("fragment_name") is not None
            and self.fragment_plate.get(info.get("fragment_name")) == "nuScenes"
        ):
            ego_vel_ref = self._ego_velocity_in_ref_frame(index, info)
            gt_bboxes_3d[:, 7:10] = gt_bboxes_3d[:, 7:10] - ego_vel_ref[None, :]

        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d,
            instance_inds=np.array(gt_track_ids, dtype=np.int64),
        )
        return anns_results


@DATASETS.register_module()
class BaiduGT_Aux2dDataset(BaiduGT_Dataset):
    """
    BaiduGT数据集，支持2D边界框辅助监督

    注意：2D和3D各自训练各自的，共享backbone。
    2D bbox通过YOLOXHead训练，推理时可作为anchor辅助3D预测。
    """

    def get_ann_info(self, index):
        # 首先获取3D标注
        anns_results = super().get_ann_info(index)
        info = self.data_infos[index]

        if self.modality["use_camera"]:
            # PKL fast-path: directly use precomputed 2D boxes from PKL.
            if isinstance(info.get("gt_boxes_2d", None), dict) and isinstance(info.get("gt_labels_2d", None), dict):
                gt_boxes_2d = info["gt_boxes_2d"]
                gt_labels_2d = info["gt_labels_2d"]
                anns_results["gt_boxes_2d"] = [
                    np.asarray(gt_boxes_2d.get(cam_id, np.empty((0, 4), dtype=np.float32)), dtype=np.float32)
                    for cam_id in self.cam_list
                ]
                anns_results["gt_labels_2d"] = [
                    np.asarray(gt_labels_2d.get(cam_id, np.empty(0, dtype=np.int64)), dtype=np.int64)
                    for cam_id in self.cam_list
                ]
            else:
                # Legacy fallback (non-PKL path): read XML on the fly.
                processed_timestamp = info["processed_timestamp"]
                fragment_path = info["fragment_path"]
                gt_boxes_2d_split_cams = []
                gt_labels_2d_split_cams = []

                for cam_id in self.cam_list:
                    xml_path = osp.join(fragment_path, f"2D_OD/{processed_timestamp}/images/{cam_id}/cam.xml")
                    if not osp.exists(xml_path):
                        gt_boxes_2d_split_cams.append(np.empty((0, 4), dtype=np.float32))
                        gt_labels_2d_split_cams.append(np.empty(0, dtype=np.int64))
                        continue

                    bbox_2d_annos = parse_xml_2d_bbox(xml_path)
                    boxes_2d, labels_2d = [], []
                    for anno_2d in bbox_2d_annos:
                        name_2d = anno_2d["name"]
                        if name_2d in CLASS_MAPPING_2D_TO_3D:
                            mapped_3d_name = CLASS_MAPPING_2D_TO_3D[name_2d]
                            if mapped_3d_name in self.CLASSES:
                                boxes_2d.append(anno_2d["bbox"])
                                labels_2d.append(self.CLASSES.index(mapped_3d_name))

                    if len(boxes_2d) == 0:
                        gt_boxes_2d_split_cams.append(np.empty((0, 4), dtype=np.float32))
                        gt_labels_2d_split_cams.append(np.empty(0, dtype=np.int64))
                    else:
                        gt_boxes_2d_split_cams.append(np.asarray(boxes_2d, dtype=np.float32))
                        gt_labels_2d_split_cams.append(np.asarray(labels_2d, dtype=np.int64))

                anns_results["gt_boxes_2d"] = gt_boxes_2d_split_cams
                anns_results["gt_labels_2d"] = gt_labels_2d_split_cams

        return anns_results


# ==================== Module-level helper functions ====================辅助函数继承nuscene数据集（test）

def _output_to_nusc_box(detection, threshold=None):
    """Convert model output to list of NuScenesBox."""
    box3d = detection["boxes_3d"]
    scores = detection["scores_3d"].numpy()
    labels = detection["labels_3d"].numpy()
    ids = detection.get("instance_ids", None)
    if threshold is not None:
        if "cls_scores" in detection:
            mask = detection["cls_scores"].numpy() >= threshold
        else:
            mask = scores >= threshold
        box3d = box3d[mask]
        scores = scores[mask]
        labels = labels[mask]
        if ids is not None:
            ids = ids[mask]

    if hasattr(box3d, "gravity_center"):
        box_gravity_center = box3d.gravity_center.numpy()
        box_dims = box3d.dims.numpy()
        nus_box_dims = box_dims[:, [1, 0, 2]]
        box_yaw = box3d.yaw.numpy()
    else:
        box3d = box3d.numpy()
        box_gravity_center = box3d[..., :3].copy()
        box_dims = box3d[..., 3:6].copy()
        nus_box_dims = box_dims[..., [1, 0, 2]]
        box_yaw = box3d[..., 6].copy()

    box_list = []
    for i in range(len(box_gravity_center)):
        quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw[i])
        if hasattr(box3d, "gravity_center"):
            velocity = (*box3d.tensor[i, 7:9], 0.0)
        else:
            velocity = (*box3d[i, 7:9], 0.0)
        box = NuScenesBox(
            box_gravity_center[i],
            nus_box_dims[i],
            quat,
            label=labels[i],
            score=scores[i],
            velocity=velocity,
        )
        if ids is not None:
            box.token = ids[i]
        box_list.append(box)
    return box_list


def _lidar_box_to_global(
    info,
    boxes,
    classes,
    eval_configs,
    eval_version="detection_cvpr_2019",
    ref_frame="ego",
    fragment_lidar_to_ego_mat=None,
):
    """Transform boxes from ref_frame (ego or lidar) to global coordinates.

    For BaiduGT data, we derive the transforms from lidar_pose and
    fragment_lidar_to_ego instead of nuScenes-style quaternion fields.
    """
    lidar_pose = info.get("lidar_pose", None)
    if lidar_pose is None or len(lidar_pose) != 7:
        return boxes

    lidar2global = _pose_vec_to_mat(lidar_pose)

    if ref_frame == "ego":
        fragment_name = info.get("fragment_name", "")
        lidar2ego = (
            fragment_lidar_to_ego_mat.get(fragment_name, None)
            if fragment_lidar_to_ego_mat
            else None
        )
        if lidar2ego is None:
            ego2global = lidar2global
        else:
            ego2global = lidar2global @ _invert_T(lidar2ego)

        ego2global_rot = pyquaternion.Quaternion(matrix=ego2global[:3, :3])
        ego2global_trans = ego2global[:3, 3]

        if lidar2ego is not None:
            lidar2ego_rot = pyquaternion.Quaternion(matrix=lidar2ego[:3, :3])
            lidar2ego_trans = lidar2ego[:3, 3]
        else:
            lidar2ego_rot = pyquaternion.Quaternion()
            lidar2ego_trans = np.zeros(3)
    else:
        lidar2ego_rot = pyquaternion.Quaternion()
        lidar2ego_trans = np.zeros(3)
        ego2global_rot = pyquaternion.Quaternion(matrix=lidar2global[:3, :3])
        ego2global_trans = lidar2global[:3, 3]

    cls_range_map = eval_configs.class_range

    box_list = []
    for box in boxes:
        if ref_frame == "ego":
            pass
        else:
            box.rotate(lidar2ego_rot)
            box.translate(lidar2ego_trans)

        radius = np.linalg.norm(box.center[:2], 2)
        cls_name = classes[box.label] if box.label < len(classes) else None
        if cls_name is not None and cls_name in cls_range_map:
            det_range = cls_range_map[cls_name]
            if radius > det_range:
                continue

        box.rotate(ego2global_rot)
        box.translate(ego2global_trans)
        box_list.append(box)
    return box_list


def _compute_center_distance_ap(gt_boxes_all, pred_boxes_all, pred_scores_all, dist_th):
    """Compute AP using center-distance matching (like nuScenes mAP).

    Args:
        gt_boxes_all: list of arrays, each (N_gt, >=2) with xy in cols 0-1.
        pred_boxes_all: list of arrays, each (N_pred, 2) with xy centers.
        pred_scores_all: list of arrays, each (N_pred,) with confidence scores.
        dist_th: center distance threshold for a match.

    Returns:
        AP value (float).
    """
    all_scores = []
    all_tp = []
    total_gt = 0

    for gt_boxes, pred_centers, pred_scores in zip(
        gt_boxes_all, pred_boxes_all, pred_scores_all
    ):
        n_gt = len(gt_boxes)
        n_pred = len(pred_centers)
        total_gt += n_gt

        if n_pred == 0:
            continue

        sort_idx = np.argsort(-pred_scores)
        pred_centers = pred_centers[sort_idx]
        pred_scores = pred_scores[sort_idx]

        matched_gt = np.zeros(n_gt, dtype=bool)

        for j in range(n_pred):
            all_scores.append(pred_scores[j])
            if n_gt == 0:
                all_tp.append(0)
                continue
            gt_xy = gt_boxes[:, :2]
            dists = np.linalg.norm(gt_xy - pred_centers[j], axis=1)
            min_idx = np.argmin(dists)
            if dists[min_idx] <= dist_th and not matched_gt[min_idx]:
                all_tp.append(1)
                matched_gt[min_idx] = True
            else:
                all_tp.append(0)

    if total_gt == 0 or len(all_scores) == 0:
        return 0.0

    sort_idx = np.argsort(-np.array(all_scores))
    all_tp = np.array(all_tp)[sort_idx]

    cum_tp = np.cumsum(all_tp)
    cum_fp = np.cumsum(1 - all_tp)
    precision = cum_tp / (cum_tp + cum_fp)
    recall = cum_tp / total_gt

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)

# 对所有的3D的框进行匹配，计算mATE，mASE，mAOE，mAVE等百度数据无法计算mAAE无属性标注


def _compute_tp_errors(gt_boxes_all, pred_boxes_all, pred_scores_all, dist_th=2.0):
    """Compute TP (True Positive) errors following nuScenes protocol.

    For each matched pred-GT pair (at *dist_th*), accumulate translation /
    scale / orientation / velocity errors.

    GT & pred box format: [x, y, z, l, w, h, yaw, vx, vy, vz]
                           0  1  2  3  4  5   6    7   8   9

    Returns dict with keys ``trans_err``, ``scale_err``, ``orient_err``,
    ``vel_err`` – each a float (mean over all TP pairs), or ``nan`` when
    there are no TP matches.
    """
    trans_errs, scale_errs, orient_errs, vel_errs = [], [], [], []

    for gt_boxes, pred_boxes, pred_scores in zip(
        gt_boxes_all, pred_boxes_all, pred_scores_all
    ):
        n_gt = len(gt_boxes)
        n_pred = len(pred_boxes)
        if n_gt == 0 or n_pred == 0:
            continue

        sort_idx = np.argsort(-pred_scores)
        pred_boxes = pred_boxes[sort_idx]

        matched_gt = np.zeros(n_gt, dtype=bool)

        for j in range(n_pred):
            gt_xy = gt_boxes[:, :2]
            dists = np.linalg.norm(gt_xy - pred_boxes[j, :2], axis=1)
            min_idx = np.argmin(dists)
            if dists[min_idx] <= dist_th and not matched_gt[min_idx]:
                matched_gt[min_idx] = True
                g = gt_boxes[min_idx]
                p = pred_boxes[j]

                # ATE: 2D center distance on BEV
                trans_errs.append(float(dists[min_idx]))

                # ASE: 1 - 3D IoU (volume-only, axis-aligned approximation)
                g_vol = max(float(g[3] * g[4] * g[5]), 1e-8)
                p_vol = max(float(p[3] * p[4] * p[5]), 1e-8)
                inter = (
                    min(float(g[3]), float(p[3]))
                    * min(float(g[4]), float(p[4]))
                    * min(float(g[5]), float(p[5]))
                )
                iou_3d = inter / (g_vol + p_vol - inter + 1e-8)
                scale_errs.append(1.0 - iou_3d)

                # AOE: smallest yaw difference (symmetric mod pi)
                diff = float(g[6]) - float(p[6])
                diff = abs(np.arctan2(np.sin(diff), np.cos(diff)))
                orient_errs.append(min(diff, np.pi - diff))

                # AVE: BEV velocity L2 difference
                if g.shape[0] >= 10 and p.shape[0] >= 10:
                    dv = np.linalg.norm(g[7:9] - p[7:9])
                    vel_errs.append(float(dv))

    return {
        "trans_err": float(np.mean(trans_errs)) if trans_errs else float("nan"),
        "scale_err": float(np.mean(scale_errs)) if scale_errs else float("nan"),
        "orient_err": float(np.mean(orient_errs)) if orient_errs else float("nan"),
        "vel_err": float(np.mean(vel_errs)) if vel_errs else float("nan"),
    }
# ==================== Module-level helper functions end====================
