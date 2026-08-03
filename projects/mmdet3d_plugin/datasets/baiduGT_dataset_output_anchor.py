import math
import os
from os import path as osp
import sys
from pathlib import Path
import cv2
import tempfile

import numpy as np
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

# 确保直接执行脚本时可以定位到项目根目录，便于导入自定义 pipeline
_CURRENT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _CURRENT_DIR.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 处理导入，兼容直接运行和模块导入
try:
    from .pipelines_for_baiduGT import * 
except (ImportError, ValueError):
    try:
        from projects.mmdet3d_plugin.datasets.pipelines_for_baiduGT import * 
    except ImportError:
        # 如果所有导入都失败，则跳过，但可能会影响功能
        pass


from sklearn.cluster import KMeans
try:
    from ..core.box3d_baiduGT import (
        X, Y, Z, W, L, H, COS_YAW
    )
except (ImportError, ValueError):
    try:
        from projects.mmdet3d_plugin.core.box3d_baiduGT import (
            X, Y, Z, W, L, H, COS_YAW
        )
    except ImportError:
        # 如果所有导入都失败，则跳过，但可能会影响功能
        pass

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
        sanity_check=None,#选择某些特定片段
        data_base_path="/defaultShare/default_group/human_factor_data/ground_truth_baidu/", #数据集根目录
        fragments="/xiaotong/Sparse4D_2D/version2/data/baiduGT/fragments.txt", # 加入训练的数据集片段名称
        pipeline=[
                dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
                dict(type="ResizeCropImage"),
                dict(type="PhotoMetricDistortionMultiViewImage"),
                dict(type="NormalizeMultiviewImage", **dict(
                    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True
                )),
                # dict(type="InstanceNameFilter", classes=[
                #     "traffic_cone",
                #     "crash_barrel",
                #     "water_horse",
                #     "road_pile",
                #     "person",
                #     "no_motor_bike",
                #     "rider",
                #     "car",
                #     "bus",
                #     "truck",
                #     "engineering_truck",
                # ]),
                dict(type="BaiduGTSparse4DAdaptor"),
                dict(
                    type="Collect",
                    keys=[
                        "img",
                        "timestamp",
                        "projection_mat",
                        "cam_distortion",
                        "image_wh",
                        "focal",
                        "gt_bboxes_3d",
                        "gt_labels_3d",
                        "lidar2cam",
                        "cam_intrinsic",
                    ],
                    meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id"],
                ),],
        classes=None,
        load_interval=1,
        with_velocity=True,
        modality=None,
        test_mode=False,
        det3d_eval_version="detection_cvpr_2019",
        track3d_eval_version="tracking_nips_2019",
        version="v1.0-trainval",
        use_valid_flag=False,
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
        self.data_base_path = data_base_path # Store the base path
        
        # Load fragments from file
        if isinstance(fragments, str) and fragments.endswith('.txt'):
            # fragments is a file path
            self.fragments = self._load_fragments_from_file(fragments)
        elif isinstance(fragments, list):
            # fragments is already a list
            self.fragments = fragments
        else:
            # Default: load from default fragments.txt file
            self.fragments = self._load_fragments_from_file()
        self.test_mode = test_mode
        self.modality = modality
        self.box_mode_3d = 0

        if classes is not None:
            self.CLASSES = classes
        self.cat2id = {name: i for i, name in enumerate(self.CLASSES)}
        self.all_fragment_camera_configs = {} # Initialize dict to store all camera configs by fragment
        self.data_infos = [] 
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
                use_camera=True, # Restore use_camera to True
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
            # Use default path
            fragments_file = osp.join(self.data_base_path, 'fragments.txt')
        else:
            # Use provided path
            fragments_file = fragments_file_path
            
        fragments = []
        
        if not osp.exists(fragments_file):
            print(f"⚠️ 未找到片段列表文件: {fragments_file}")
            return fragments
            
        try:
            with open(fragments_file, 'r', encoding='utf-8') as f:
                for line in f:
                    fragment_name = line.strip()
                    if fragment_name and not fragment_name.startswith('#'):  # Skip empty lines and comments
                        fragments.append(fragment_name)
            print(f"✅ 从 {fragments_file} 加载 {len(fragments)} 个片段")#: {fragments}
        except Exception as e:
            print(f"❌ 读取片段列表文件失败 {fragments_file}: {e}")
            
        return fragments

    def _load_all_fragment_data(self):
        for fragment_name in self.fragments:
            fragment_path = osp.join(self.data_base_path, fragment_name)
            config_file_path = osp.join(fragment_path, 'car_config.txt')
            ann_file_path = osp.join(fragment_path, 'labeled.txt') # Assuming the annotation file is now 'labeled.txt'

            # Load camera configs for the current fragment
            fragment_camera_configs = self._load_fragment_camera_configs(config_file_path)
            self.all_fragment_camera_configs[fragment_name] = fragment_camera_configs

            # Load annotations for the current fragment
            fragment_data_list = self._load_fragment_annotations(ann_file_path, fragment_path, fragment_name)
            self.data_infos.extend(fragment_data_list)
        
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
        # JSON 文件目录，相对于 data_root
        base_json_path = osp.join(fragment_path, '3D_OD/lidar')

        if osp.exists(ann_file_path):
            # 优先从标注txt的 pre_extra 列解析标注
            with open(ann_file_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter='\t')
                headers = next(reader)  # 跳过表头

                # 定位需要的列
                header_to_idx = {h: i for i, h in enumerate(headers)}
                has_pre_extra = 'pre_extra' in header_to_idx

                for row in reader:
                    record = {}
                    # 解析常规列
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
                    processed_timestamp = raw_timestamp // 1000  # 微秒 → 毫秒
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
                                # 兼容结构：
                                # 1) {'label': {'3D': [ ... ]}} 
                                # 2) {'annotations': [ ... ]}
                                # 3) 直接为 list
                                if isinstance(pre_extra, dict) and 'label' in pre_extra:
                                    annotations = pre_extra.get('label', {}).get('3D', []) or []
                                elif isinstance(pre_extra, dict) and 'annotations' in pre_extra:
                                    annotations = pre_extra.get('annotations', []) or []
                                elif isinstance(pre_extra, list):
                                    annotations = pre_extra
                                else:
                                    annotations = []

                                for obj in annotations:
                                    # 位置/尺寸
                                    pos = obj.get('position', {})
                                    size = obj.get('size', {})
                                    rot_dict = obj.get('rotation', {})
                                    attr = obj.get('attribute', {})

                                    x = pos.get('x', 0.0)
                                    y = pos.get('y', 0.0)
                                    z = pos.get('z', 0.0)
                                    # size 可能为 dict 或 list [l, w, h]
                                    
                                    l, w, h = float(size[0]), float(size[1]), float(size[2])
                                    

                                    rot = rot_dict.get('phi', 0.0)

                                    # 优先使用 attribute.type / id，其次退回顶层
                                    cls_name = attr.get('type', obj.get('type'))
                                    track_id = attr.get('id')

                                    # 速度分解（无俯仰角，vz=0）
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

                    # 从对应的 JSON 获取 lidar_pose（若存在）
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
        # 遍历 base_json_path 下的 JSON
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
        """
        Set each sequence to be a different group
        """
        res = []

        fragment_to_sequence_id = {}
        curr_sequence_id = 0
        print(f"len(self.data_infos): {len(self.data_infos)}")
        print(f"len(self.data_infos): {len(self.data_infos)}")
        print(f"len(self.data_infos): {len(self.data_infos)}")
       


        for idx in range(len(self.data_infos)):
            fragment_name = self.data_infos[idx]['fragment_name']
            if fragment_name not in fragment_to_sequence_id:
                fragment_to_sequence_id[fragment_name] = curr_sequence_id
                curr_sequence_id += 1
            res.append(fragment_to_sequence_id[fragment_name])

        self.flag = np.array(res, dtype=np.int64)

        # Retain sequences_split_num logic for splitting within fragments if needed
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
             
                try:
                    assert len(new_flags) == len(self.flag)
                    assert (
                        len(np.bincount(new_flags))
                        == len(np.bincount(self.flag)) * self.sequences_split_num
                    )
                except AssertionError:
                    print(
                        f"⚠️ Warning: sequences_split_num={self.sequences_split_num} split failed for small dataset, fallback to per-sample grouping"
                    )
                    self.flag = np.arange(len(self.data_infos), dtype=np.int64)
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

    def __getitem__(self, idx):
        if isinstance(idx, dict):
            aug_config = idx["aug_config"]
            idx = idx["idx"]
        else:
            aug_config = self.get_augmentation()
        data = self.get_data_info(idx)
        data["aug_config"] = aug_config
        data = self.pipeline(data)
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
        processed_timestamp = info['processed_timestamp']
        fragment_name = info['fragment_name']
        fragment_path = info['fragment_path']
        
        lidar_path = osp.join(fragment_path, f'frames/{processed_timestamp}/pointclouds/lidar_main/{processed_timestamp}.pcd')

        cam_list = ['cam0', 'cam1', 'cam3', 'cam8', 'cam9', 'cam10', 'cam11', 'cam12', 'cam13']
        image_paths = []
        for cam_id in cam_list:
            image_paths.append(osp.join(fragment_path, f'frames/{processed_timestamp}/images/{cam_id}/cam.jpg'))

        input_dict = dict(
            sample_idx=str(processed_timestamp), # Use processed_timestamp as sample_idx
            pts_filename=lidar_path,
            sweeps=[], # BaiduGT does not provide sweeps directly in this format
            timestamp=info["timestamp"] / 1e6,
        )
        input_dict['processed_timestamp'] = processed_timestamp
        # input_dict['timestamp'] = info["timestamp"] / 1e6 # Redundant, already set above
        input_dict['img_filename'] = image_paths # Add image paths here

        lidar2global = np.eye(4)
        if 'lidar_pose' in info and info['lidar_pose'] is not None:
            lidar_pose = info['lidar_pose']
            # lidar_pose is [x, y, z, qx, qy, qz, qw]
            # pyquaternion expects (w, x, y, z)
            lidar2global[:3, :3] = pyquaternion.Quaternion(
                lidar_pose[6], lidar_pose[3], lidar_pose[4], lidar_pose[5]
            ).rotation_matrix
            lidar2global[:3, 3] = np.array(lidar_pose[:3])
        input_dict["lidar2global"] = lidar2global

        if self.modality["use_camera"]:
            lidar2img_rts = []
            cam_intrinsic = [] # List of dicts {'K': np.array, 'D': np.array}
            lidar2cam_rts = [] # List of np.array
            
            current_fragment_camera_configs = self.all_fragment_camera_configs[fragment_name]

            for cam_id_full in cam_list:
                cam_id = cam_id_full # e.g., 'cam0'
                if cam_id in current_fragment_camera_configs:
                    cam_config = current_fragment_camera_configs[cam_id]
                    # extrinsic is camera to lidar, we need lidar to camera
                    cam2lidar_extrinsic = cam_config['extrinsic']
                    
                    # cam2lidar_extrinsic is [x, y, z, qx, qy, qz, qw]
                    cam_t = cam2lidar_extrinsic[:3]
                    cam_q = pyquaternion.Quaternion(cam2lidar_extrinsic[6], cam2lidar_extrinsic[3], cam2lidar_extrinsic[4], cam2lidar_extrinsic[5])
                    
                    lidar2cam_r = cam_q.inverse.rotation_matrix
                    lidar2cam_t = -np.dot(lidar2cam_r, cam_t)

                    lidar2cam_rt = np.eye(4)
                    lidar2cam_rt[:3, :3] = lidar2cam_r
                    lidar2cam_rt[:3, 3] = lidar2cam_t
                    lidar2cam_rts.append(lidar2cam_rt) # Add to the new list

                    # Intrinsic matrix K and Distortion coefficients D
                    K = cam_config['K']
                    D = cam_config['D']

                    cam_intrinsic.append({'K': K, 'D': D}) # Store K and D as a dictionary

                    # lidar2img_rt
                    viewpad = np.eye(4)
                    viewpad[:K.shape[0], :K.shape[1]] = K
                    lidar2img_rt = viewpad @ lidar2cam_rt
                    lidar2img_rts.append(lidar2img_rt)
                else:
                    # If camera config is not found, append placeholders
                    cam_intrinsic.append({'K': np.eye(3), 'D': np.zeros(5)}) # Placeholder for K and D
                    lidar2img_rts.append(np.eye(4))
                    lidar2cam_rts.append(np.eye(4)) # Add placeholder for lidar2cam_rt

            input_dict.update(
                dict(
                    lidar2img=lidar2img_rts,
                    cam_intrinsic=cam_intrinsic, # Pass as list of dicts
                    lidar2cam=lidar2cam_rts, # Pass as list of numpy arrays
                )
            )
        ##
        annos = self.get_ann_info(index)
        input_dict.update(annos)

        return input_dict

    def get_ann_info(self, index):
        info = self.data_infos[index]
        
        if len(info['annos']['boxes']) == 0:
            gt_bboxes_3d = np.zeros((0, 10), dtype=np.float32)
        else:
            gt_bboxes_3d = np.array(info['annos']['boxes'], dtype=np.float32)
        gt_names_3d = info['annos']['names']
        gt_track_ids = info['annos']['track_ids']
        # gt_scores = info['annos']['scores'] # Scores are not directly used as gt_scores for training

        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat in self.CLASSES:
                gt_labels_3d.append(self.CLASSES.index(cat))
            else:
                gt_labels_3d.append(-1)
        gt_labels_3d = np.array(gt_labels_3d)

        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d,
            instance_inds=np.array(gt_track_ids, dtype=np.int), # Using track_ids as instance_inds
        )
        return anns_results

    def _format_bbox(self, results, jsonfile_prefix=None, tracking=False):
        nusc_annos = {}
        mapped_class_names = self.CLASSES

        print("Start to convert detection format...")
        for sample_id, det in enumerate(mmcv.track_iter_progress(results)):
            annos = []
            boxes = output_to_nusc_box(
                det, threshold=self.tracking_threshold if tracking else None
            )
            sample_token = self.data_infos[sample_id]["token"]
            boxes = lidar_nusc_box_to_global(
                self.data_infos[sample_id],
                boxes,
                mapped_class_names,
                self.det3d_eval_configs,
                self.det3d_eval_version,
            )
            for i, box in enumerate(boxes):
                name = mapped_class_names[box.label]
                if tracking and name in [
                    "barrier",
                    "traffic_cone",
                    "construction_vehicle",
                ]:
                    continue
                if np.sqrt(box.velocity[0] ** 2 + box.velocity[1] ** 2) > 0.2:
                    if name in [
                        "car",
                        "construction_vehicle",
                        "bus",
                        "truck",
                        "trailer",
                    ]:
                        attr = "vehicle.moving"
                    elif name in ["bicycle", "motorcycle"]:
                        attr = "cycle.with_rider"
                    else:
                        attr = NuScenes3DDetTrackDataset.DefaultAttribute[name]
                else:
                    if name in ["pedestrian"]:
                        attr = "pedestrian.standing"
                    elif name in ["bus"]:
                        attr = "vehicle.stopped"
                    else:
                        attr = NuScenes3DDetTrackDataset.DefaultAttribute[name]

                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=box.center.tolist(),
                    size=box.wlh.tolist(),
                    rotation=box.orientation.elements.tolist(),
                    velocity=box.velocity[:2].tolist(),
                )
                if not tracking:
                    nusc_anno.update(
                        dict(
                            detection_name=name,
                            detection_score=box.score,
                            attribute_name=attr,
                        )
                    )
                else:
                    nusc_anno.update(
                        dict(
                            tracking_name=name,
                            tracking_score=box.score,
                            tracking_id=str(box.token),
                        )
                    )

                annos.append(nusc_anno)
            nusc_annos[sample_token] = annos
        nusc_submissions = {
            "meta": self.modality,
            "results": nusc_annos,
        }

        mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, "results_nusc.json")
        print("Results writes to", res_path)
        mmcv.dump(nusc_submissions, res_path)
        return res_path

    def _evaluate_single(
        self, result_path, logger=None, result_name="img_bbox", tracking=False
    ):
        from nuscenes import NuScenes

        output_dir = osp.join(*osp.split(result_path)[:-1])
        nusc = NuScenes(
            version=self.version, dataroot=self.data_root, verbose=False
        )
        eval_set_map = {
            "v1.0-mini": "mini_val",
            "v1.0-trainval": "val",
        }
        if not tracking:
            from nuscenes.eval.detection.evaluate import NuScenesEval

            nusc_eval = NuScenesEval(
                nusc,
                config=self.det3d_eval_configs,
                result_path=result_path,
                eval_set=eval_set_map[self.version],
                output_dir=output_dir,
                verbose=True,
            )
            nusc_eval.main(render_curves=False)

            # record metrics
            metrics = mmcv.load(osp.join(output_dir, "metrics_summary.json"))
            detail = dict()
            metric_prefix = f"{result_name}_NuScenes"
            for name in self.CLASSES:
                for k, v in metrics["label_aps"][name].items():
                    val = float("{:.4f}".format(v))
                    detail[
                        "{}/{}_AP_dist_{}".format(metric_prefix, name, k)
                    ] = val
                for k, v in metrics["label_tp_errors"][name].items():
                    val = float("{:.4f}".format(v))
                    detail["{}/{}_{}".format(metric_prefix, name, k)] = val
                for k, v in metrics["tp_errors"].items():
                    val = float("{:.4f}".format(v))
                    detail[
                        "{}/{}".format(metric_prefix, self.ErrNameMapping[k])
                    ] = val

            detail["{}/NDS".format(metric_prefix)] = metrics["nd_score"]
            detail["{}/mAP".format(metric_prefix)] = metrics["mean_ap"]
        else:
            from nuscenes.eval.tracking.evaluate import TrackingEval

            nusc_eval = TrackingEval(
                config=self.track3d_eval_configs,
                result_path=result_path,
                eval_set=eval_set_map[self.version],
                output_dir=output_dir,
                verbose=True,
                nusc_version=self.version,
                nusc_dataroot=self.data_root,
            )
            metrics = nusc_eval.main()

            # record metrics
            metrics = mmcv.load(osp.join(output_dir, "metrics_summary.json"))
            print(metrics)
            detail = dict()
            metric_prefix = f"{result_name}_NuScenes"
            keys = [
                "amota",
                "amotp",
                "recall",
                "motar",
                "gt",
                "mota",
                "motp",
                "mt",
                "ml",
                "faf",
                "tp",
                "fp",
                "fn",
                "ids",
                "frag",
                "tid",
                "lgd",
            ]
            for key in keys:
                detail["{}/{}".format(metric_prefix, key)] = metrics[key]

        return detail

    def format_results(self, results, jsonfile_prefix=None, tracking=False):
        assert isinstance(results, list), "results must be a list"

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, "results")
        else:
            tmp_dir = None

        if not ("pts_bbox" in results[0] or "img_bbox" in results[0]):
            result_files = self._format_bbox(
                results, jsonfile_prefix, tracking=tracking
            )
        else:
            result_files = dict()
            for name in results[0]:
                print(f"\nFormating bboxes of {name}")
                results_ = [out[name] for out in results]
                tmp_file_ = osp.join(jsonfile_prefix, name)
                result_files.update(
                    {
                        name: self._format_bbox(
                            results_, tmp_file_, tracking=tracking
                        )
                    }
                )
        return result_files, tmp_dir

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
        for metric in ["detection", "tracking"]:
            tracking = metric == "tracking"
            if tracking and not self.tracking:
                continue
            result_files, tmp_dir = self.format_results(
                results, jsonfile_prefix, tracking=tracking
            )

            if isinstance(result_files, dict):
                results_dict = dict()
                for name in result_names:
                    ret_dict = self._evaluate_single(
                        result_files[name], tracking=tracking
                    )
                results_dict.update(ret_dict)
            elif isinstance(result_files, str):
                results_dict = self._evaluate_single(
                    result_files, tracking=tracking
                )
            if tmp_dir is not None:
                tmp_dir.cleanup()

        if show or out_dir:
            self.show(results, save_dir=out_dir, show=show, pipeline=pipeline)
        return results_dict

    def show(self, results, save_dir=None, show=False, pipeline=None):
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
                    color.append(self.ID_COLOR_MAP[id])
            else:
                color = (255, 0, 0)

            # ===== draw boxes_3d to images =====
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

            # ===== draw boxes_3d to BEV =====
            bev = draw_lidar_bbox3d_on_bev(
                pred_bboxes_3d,
                bev_size=img.shape[0] * 2,
                color=color,
            )

            # ===== put text and concat =====
            for j, name in enumerate(
                [
                    "front",
                    "front right",
                    "front left",
                    "rear",
                    "rear left",
                    "rear right",
                ]
            ):
                imgs[j] = cv2.rectangle(
                    imgs[j],
                    (0, 0),
                    (440, 80),
                    color=(255, 255, 255),
                    thickness=-1,
                )
                w, h = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 2, 2)[0]
                text_x = int(220 - w / 2)
                text_y = int(40 + h / 2)

                imgs[j] = cv2.putText(
                    imgs[j],
                    name,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
            image = np.concatenate(
                [
                    np.concatenate([imgs[2], imgs[0], imgs[1]], axis=1),
                    np.concatenate([imgs[5], imgs[3], imgs[4]], axis=1),
                ],
                axis=0,
            )
            image = np.concatenate([image, bev], axis=1)

            # ===== save video =====
            if videoWriter is None:
                videoWriter = cv2.VideoWriter(
                    os.path.join(save_dir, "video.avi"),
                    fourcc,
                    7,
                    image.shape[:2][::-1],
                )
            cv2.imwrite(os.path.join(save_dir, f"{i}.jpg"), image)
            videoWriter.write(image)
        videoWriter.release()


def output_to_nusc_box(detection, threshold=None):
    box3d = detection["boxes_3d"]
    scores = detection["scores_3d"].numpy()
    labels = detection["labels_3d"].numpy()
    if "instance_ids" in detection:
        ids = detection["instance_ids"]  # .numpy()
    if threshold is not None:
        if "cls_scores" in detection:
            mask = detection["cls_scores"].numpy() >= threshold
        else:
            mask = scores >= threshold
        box3d = box3d[mask]
        scores = scores[mask]
        labels = labels[mask]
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

    # TODO: check whether this is necessary
    # with dir_offset & dir_limit in the head
    # box_yaw = -box_yaw - np.pi / 2

    box_list = []
    for i in range(len(box3d)):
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
        if "instance_ids" in detection:
            box.token = ids[i]
        box_list.append(box)
    return box_list


def lidar_nusc_box_to_global(
    info,
    boxes,
    classes,
    eval_configs,
    eval_version="detection_cvpr_2019",
):
    box_list = []
    for i, box in enumerate(boxes):
        # Move box to ego vehicle coord system
        box.rotate(pyquaternion.Quaternion(info["lidar2ego_rotation"]))
        box.translate(np.array(info["lidar2ego_translation"]))
        # filter det in ego.
        cls_range_map = eval_configs.class_range
        radius = np.linalg.norm(box.center[:2], 2)
        det_range = cls_range_map[classes[box.label]]
        if radius > det_range:
            continue
        # Move box to global coord system
        box.rotate(pyquaternion.Quaternion(info["ego2global_rotation"]))
        box.translate(np.array(info["ego2global_translation"]))
        box_list.append(box)
    return box_list




def get_kmeans_anchor_from_data_infos(
    dataset,
    num_anchor=900,
    detection_range=100,
    output_file_name="baiduGT_kmeans900.npy",
    verbose=False,
    sample_ratio=1.0,
):
    all_gt_boxes = []
    for i in range(len(dataset.data_infos)):
        info = dataset.data_infos[i]
        if 'annos' in info and 'boxes' in info['annos']:
            gt_boxes_3d = np.array(info['annos']['boxes'], dtype=np.float32)
            if len(gt_boxes_3d) > 0:
                all_gt_boxes.append(gt_boxes_3d)

    if len(all_gt_boxes) == 0:
        print("No ground truth boxes found for anchor clustering.")
        return

    gt_boxes = np.concatenate(all_gt_boxes, axis=0)
    distance = np.linalg.norm(gt_boxes[:, :3], axis=-1, ord=2)
    mask = distance <= detection_range
    gt_boxes = gt_boxes[mask]

    if sample_ratio < 1.0:
        sample_ratio = max(sample_ratio, 0.0)
        sample_size = int(len(gt_boxes) * sample_ratio)
        if sample_size < num_anchor:
            print(f"Sample size ({sample_size}) smaller than num_anchor ({num_anchor}), adjusting sample_size to num_anchor.")
            sample_size = num_anchor
        perm = np.random.permutation(len(gt_boxes))[:sample_size]
        gt_boxes = gt_boxes[perm]

    if len(gt_boxes) < num_anchor:
        print(f"Warning: Number of filtered GT boxes ({len(gt_boxes)}) is less than num_anchor ({num_anchor}). Adjusting num_anchor.")
        num_anchor = len(gt_boxes)
        if num_anchor == 0:
            print("No valid GT boxes after filtering by detection range. Cannot perform KMeans.")
            return
    
    clf = KMeans(n_clusters=num_anchor, random_state=0, n_init=10, verbose=verbose)
    print("===========Starting kmeans, please wait.===========")
    clf.fit(gt_boxes[:, [X, Y, Z]])
    anchor = np.zeros((num_anchor, 11), dtype=np.float32)
    anchor[:, [X, Y, Z]] = clf.cluster_centers_
    
    # Calculate mean dimensions for L, W, H. Only consider positive dimensions.
    valid_dims = gt_boxes[:, [W, L, H]] 
    valid_dims = valid_dims[np.all(valid_dims > 0, axis=1)]
    
    if len(valid_dims) > 0:
        anchor[:, [3, 4, 5]] = np.log(valid_dims.mean(axis=0))
    else:
        print("Warning: No valid dimensions found for calculating mean L, W, H. Using default log(1.0) = 0 for dimensions.")
        anchor[:, [3, 4, 5]] = 0 # log(1.0) = 0
    
    anchor[:, COS_YAW] = 1
    np.save(output_file_name, anchor)
    print(f"===========Done! Save results to {output_file_name}.===========")




#For debuging and calling anchor clustering
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate BaiduGT anchors via KMeans.")
    parser.add_argument("--fragments", type=str, default=None,
                        help="Path to fragments.txt; default使用BaiduGT_Dataset默认配置")
    parser.add_argument("--num-anchor", type=int, default=900, help="Anchor数量（聚类中心数）")
    parser.add_argument("--detection-range", type=float, default=80,
                        help="聚类前过滤的最大距离（米）")
    parser.add_argument("--output", type=str, default="baiduGT_kmeans900.npy",
                        help="输出 anchor 文件名")
    parser.add_argument("--sample-ratio", type=float, default=1.0,
                        help="采样比例（0-1），先随机采样再聚类，降低大规模数据的耗时")
    parser.add_argument("--verbose", action="store_true", help="KMeans verbose 开关")
    args = parser.parse_args()

    if args.fragments:
        dataset = BaiduGT_Dataset(data_base_path="/defaultShare/default_group/human_factor_data/ground_truth_baidu",
                                  fragments=args.fragments)
    else:
        dataset = BaiduGT_Dataset()

    print(f"Loaded fragments: {dataset.fragments}")
    get_kmeans_anchor_from_data_infos(
        dataset,
        num_anchor=args.num_anchor,
        detection_range=args.detection_range,
        output_file_name=args.output,
        verbose=args.verbose,
        sample_ratio=args.sample_ratio,
    )
