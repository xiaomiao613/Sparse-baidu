"""
生成BaiduGT数据集的PKL文件，用于加速数据加载（对齐 origin/muyun_dev 的内部实现路径）。

特性：
- ✨ 多进程并行处理，大幅提升生成速度
- 📦 PKL 不会打包图像/点云内容，只存索引与标注/标定等结构化信息
- 🎯 默认会把 2D 标注（gt_boxes_2d/gt_labels_2d）写进每个 sample（与 origin/muyun_dev 对齐）
- 🚫 硬性约束：不做任何基于距离的过滤（例如 55m filter）
- ⚠️  现阶段：由于 labeled.txt（pre_extra）可能不可靠，默认不使用 labeled.txt 生成 3D 标注；
  如需恢复（待 labeled.txt 质量确认后），请使用 `--use-labeled-txt`

使用示例：
# 基础用法（自动使用所有CPU核心）
python tools/create_baidugt_pkl.py \
  --data-root /default_group/human_factor_data/ground_truth_baidu \
  --fragments data/baiduGT/fragments_100W.txt \
  --out-dir data/baiduGT \
  --split train \
  --ref-frame ego \
  --cam-list cam0 cam1 cam8 cam9 cam10 cam11

# 指定进程数（推荐：避免过载）
python tools/create_baidugt_pkl.py \
  --data-root /defaultShare/default_group/human_factor_data/ground_truth_baidu \
  --fragments data/baiduGT/fragments_100W.txt \
  --out-dir data/baiduGT \
  --split train \
  --ref-frame ego \
  --num-workers 16
"""

import argparse
import csv
import json
import os
import os.path as osp
import pickle
import xml.etree.ElementTree as ET
from functools import partial
from multiprocessing import Pool, cpu_count

import numpy as np
from tqdm import tqdm


# BaiduGT类别定义（与项目配置保持一致）
CLASS_NAMES = [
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
]


# 2D 到 3D 类别映射：合并多种历史命名（兼容不同 XML 标注）
CLASS_MAPPING_2D_TO_3D = {
    # common
    "traffic_cone": "traffic_cone",
    "crash_barrel": "crash_barrel",
    "water_horse": "water_horse",
    "road_pile": "road_pile",
    "car": "car",
    "van": "car",
    "bus": "bus",
    "truck": "truck",
    "engineering_truck": "engineering_truck",
    # persons / riders
    "person": "person",
    "pedestrian": "person",
    "rider": "rider",
    "bicyclist": "rider",
    "motorcyclist": "rider",
    "tricyclist": "rider",
    # no-motor-bike
    "bicycle": "no_motor_bike",
    "motorcycle": "no_motor_bike",
    "tricycle": "no_motor_bike",
}


DEFAULT_CAM_LIST_6V = ["cam0", "cam1", "cam8", "cam9", "cam10", "cam11"]


def _quat_xyzw_to_rot(qx, qy, qz, qw):
    """Quaternion (x,y,z,w) -> 3x3 rotation matrix."""
    # normalized for safety
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    s = 2.0 / n
    x, y, z, w = qx, qy, qz, qw
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    R = np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float32,
    )
    return R


def convert_pose_to_matrix(pose):
    """7D pose [x,y,z,qx,qy,qz,qw] -> 4x4 matrix; or flatten 16 -> reshape."""
    pose = np.asarray(pose, dtype=np.float32).flatten()
    if pose.size == 7:
        tx, ty, tz, qx, qy, qz, qw = pose.tolist()
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = _quat_xyzw_to_rot(qx, qy, qz, qw)
        T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
        return T
    if pose.size == 16:
        return pose.reshape(4, 4).astype(np.float32)
    raise ValueError(f"Unsupported pose length={pose.size}, expect 7 or 16")


def parse_xml_2d_bbox(xml_path):
    if not osp.exists(xml_path):
        return []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        ann = []
        for obj in root.findall("object"):
            name = obj.find("name").text
            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)
            ann.append({"name": name, "bbox": [xmin, ymin, xmax, ymax]})
        return ann
    except Exception as e:
        print(f"❌ 解析XML失败 {xml_path}: {e}")
        return []


def load_fragments_from_file(fragments_file_path):
    fragments = []
    if not osp.exists(fragments_file_path):
        print(f"⚠️ 未找到片段列表文件: {fragments_file_path}")
        return fragments
    with open(fragments_file_path, "r", encoding="utf-8") as f:
        for line in f:
            fragment_name = line.strip()
            if fragment_name and not fragment_name.startswith("#"):
                fragments.append(fragment_name)
    print(f"✅ 从 {fragments_file_path} 加载 {len(fragments)} 个片段")
    return fragments


def load_camera_configs(config_file_path, ref_frame="ego", fragment_name=None):
    camera_configs = {}
    plate = None
    lidar_to_ego_matrix = None
    lidar_to_ego_vec = None

    if not osp.exists(config_file_path):
        print(f"⚠️ 未找到相机配置文件: {config_file_path}")
        return camera_configs, plate, lidar_to_ego_matrix, lidar_to_ego_vec

    with open(config_file_path, "r", encoding="utf-8") as f:
        config_data = json.load(f)
    plate = config_data.get("plate")

    if ref_frame == "ego":
        for sensor in config_data.get("sensors", []):
            if sensor.get("type") == "lidar" and sensor.get("name") == "lidar_main":
                lidar_main_to_ego = sensor.get("extrinsic", {}).get("to_ego")
                if lidar_main_to_ego is not None:
                    lidar_to_ego_vec = np.array(lidar_main_to_ego, dtype=np.float32)
                    lidar_to_ego_matrix = convert_pose_to_matrix(lidar_main_to_ego)
                break
        if lidar_to_ego_matrix is None:
            raise ValueError(
                f"ref_frame='ego' but missing lidar_main.to_ego; fragment={fragment_name}, config={config_file_path}"
            )

    for sensor in config_data.get("sensors", []):
        if sensor.get("type") != "pinhole_camera":
            continue
        topic = sensor.get("topic")
        if not topic or "/video" not in topic:
            continue
        cam_id_str = topic.split("/video")[1].split("/")[0]
        cam_id = f"cam{cam_id_str}"

        if ref_frame == "ego":
            extrinsic = sensor.get("extrinsic", {}).get("to_ego")
            if extrinsic is None:
                raise ValueError(
                    f"ref_frame='ego' but camera {cam_id} missing to_ego; fragment={fragment_name}"
                )
        else:
            extrinsic = sensor.get("extrinsic", {}).get("to_lidar_main")

        intrinsic_K = sensor.get("intrinsic", {}).get("K")
        intrinsic_D = sensor.get("intrinsic", {}).get("D")

        if extrinsic is None or intrinsic_K is None or intrinsic_D is None:
            continue
        extrinsic_vec = np.asarray(extrinsic, dtype=np.float32).flatten()
        camera_configs[cam_id] = {
            "extrinsic": extrinsic_vec,
            "K": np.asarray(intrinsic_K, dtype=np.float32),
            "D": np.asarray(intrinsic_D, dtype=np.float32),
        }

    return camera_configs, plate, lidar_to_ego_matrix, lidar_to_ego_vec


def _is_nuscenes_fragment(plate):
    return plate == "nuScenes"


def format_absolute_timestamp(processed_timestamp, plate):
    # Keep consistent with current dataset expectation: store timestamps in microseconds.
    # Some sources may provide millisecond-level timestamps; auto-normalize to microseconds.
    ts = int(processed_timestamp)
    if ts < 100_000_000_000_000:  # < 1e14 => very likely milliseconds
        ts *= 1000
    return ts


def parse_3d_annotations_from_json(json_data, ref_frame="ego", lidar_to_ego=None):
    boxes, names, track_ids, scores = [], [], [], []
    lidar_pose = None
    lidar_velocity = None
    od_data = json_data.get("3d_od", {})
    annotations = od_data.get("annotations", [])
    lidar_pose = od_data.get("lidar_pose", None)
    lv = od_data.get("lidar_velocity", None)
    if isinstance(lv, dict):
        lidar_velocity = [
            float(lv.get("vx", 0.0)),
            float(lv.get("vy", 0.0)),
            float(lv.get("vz", 0.0)),
        ]
    elif isinstance(lv, (list, tuple)) and len(lv) >= 3:
        lidar_velocity = [float(lv[0]), float(lv[1]), float(lv[2])]

    for obj in annotations:
        loc = obj.get("location", {})
        size = obj.get("size", {})
        rot_dict = obj.get("rotation", {})
        vel = obj.get("velocity", {})

        x, y, z = loc.get("x", 0.0), loc.get("y", 0.0), loc.get("z", 0.0)
        l, w, h = size.get("l", 0.0), size.get("w", 0.0), size.get("h", 0.0)
        yaw = rot_dict.get("yaw", 0.0)
        vx, vy, vz = vel.get("vx", 0.0), vel.get("vy", 0.0), vel.get("vz", 0.0)

        cls_name = obj.get("type", "unknown")
        track_id = obj.get("track_id", -1)
        score = obj.get("score_3d", 1.0)

        box = [x, y, z, l, w, h, yaw, vx, vy, vz]

        if ref_frame == "ego" and lidar_to_ego is not None:
            box_array = np.array([x, y, z, 1.0], dtype=np.float32)
            box_transformed = lidar_to_ego @ box_array
            box[:3] = box_transformed[:3].tolist()

            R = lidar_to_ego[:3, :3]
            dir_vec = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32)
            dir_transformed = R @ dir_vec
            box[6] = float(np.arctan2(dir_transformed[1], dir_transformed[0]))

            v_vec = np.array([vx, vy, vz], dtype=np.float32)
            v_transformed = R @ v_vec
            box[7:10] = v_transformed.tolist()

        boxes.append(box)
        names.append(cls_name)
        track_ids.append(track_id)
        scores.append(score)

    return boxes, names, track_ids, scores, lidar_pose, lidar_velocity


def _build_data_info(
    processed_timestamp,
    fragment_name,
    fragment_path,
    cam_list,
    boxes,
    names,
    track_ids,
    scores,
    record,
    camera_configs,
    plate,
):
    # 2D 标注：优先新格式，不存在则用旧格式（对齐 origin/muyun_dev）
    gt_boxes_2d = {}
    gt_labels_2d = {}
    for cam_id in cam_list:
        xml_path_old = osp.join(
            fragment_path, f"frames/{processed_timestamp}/labels/{cam_id}/cam.xml"
        )
        xml_path_new = osp.join(
            fragment_path, f"2D_OD/{processed_timestamp}/images/{cam_id}/cam.xml"
        )
        if osp.exists(xml_path_new):
            xml_path = xml_path_new
        elif osp.exists(xml_path_old):
            xml_path = xml_path_old
        else:
            xml_path = None

        boxes_2d, labels_2d = [], []
        if xml_path is not None:
            bbox_2d_annos = parse_xml_2d_bbox(xml_path)
            for anno_2d in bbox_2d_annos:
                name_2d = anno_2d["name"]
                if name_2d in CLASS_MAPPING_2D_TO_3D:
                    mapped = CLASS_MAPPING_2D_TO_3D[name_2d]
                    if mapped in CLASS_NAMES:
                        boxes_2d.append(anno_2d["bbox"])
                        labels_2d.append(CLASS_NAMES.index(mapped))

        gt_boxes_2d[cam_id] = (
            np.array(boxes_2d, dtype=np.float32)
            if boxes_2d
            else np.empty((0, 4), dtype=np.float32)
        )
        gt_labels_2d[cam_id] = (
            np.array(labels_2d, dtype=np.int64)
            if labels_2d
            else np.empty(0, dtype=np.int64)
        )

    data_info = {
        "timestamp": format_absolute_timestamp(processed_timestamp, plate),
        "processed_timestamp": int(processed_timestamp),
        "fragment_name": fragment_name,
        "fragment_path": fragment_path,
        "datasetId": record.get("datasetId", 0),
        "argType": record.get("argType", 0),
        "annos": {
            "boxes": boxes,
            "names": names,
            "track_ids": track_ids,
            "scores": scores,
        },
        "gt_boxes_2d": gt_boxes_2d,
        "gt_labels_2d": gt_labels_2d,
        "camera_configs": camera_configs,
    }
    if "lidar_pose" in record:
        data_info["lidar_pose"] = record["lidar_pose"]
    if "lidar_velocity" in record:
        data_info["lidar_velocity"] = record["lidar_velocity"]
    return data_info


def load_fragment_annotations(
    ann_file_path,
    fragment_path,
    fragment_name,
    cam_list,
    camera_configs,
    plate,
    ref_frame="ego",
    lidar_to_ego=None,
    use_labeled_txt=False,
):
    data_list = []
    use_labeled_txt = bool(use_labeled_txt) and osp.exists(ann_file_path)
    json_dir = osp.join(fragment_path, "3D_OD/lidar")
    use_json_files = osp.exists(json_dir) and osp.isdir(json_dir)

    if not use_labeled_txt and not use_json_files:
        print(f"⚠️ 未找到标注文件: {ann_file_path} 或 {json_dir}")
        return data_list

    if use_labeled_txt:
        with open(ann_file_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            headers = next(reader)
            header_to_idx = {h: i for i, h in enumerate(headers)}
            has_pre_extra = "pre_extra" in header_to_idx

            for row in reader:
                record = {}
                if "timestamp" in header_to_idx:
                    ts_str = row[header_to_idx["timestamp"]].strip()
                    record["timestamp"] = int(ts_str) if ts_str else 0
                if "datasetId" in header_to_idx:
                    ds_str = row[header_to_idx["datasetId"]].strip()
                    record["datasetId"] = int(ds_str) if ds_str else 0
                if "argType" in header_to_idx:
                    at_str = row[header_to_idx["argType"]].strip()
                    record["argType"] = int(at_str) if at_str else 0

                raw_timestamp = record.get("timestamp", 0)
                processed_timestamp = raw_timestamp // 1000

                # ensure at least one image exists
                image_exists = False
                for cam_id in cam_list:
                    image_path = osp.join(
                        fragment_path,
                        f"frames/{processed_timestamp}/images/{cam_id}/cam.jpg",
                    )
                    if osp.exists(image_path):
                        image_exists = True
                        break
                if not image_exists:
                    continue

                boxes, names, track_ids, scores = [], [], [], []
                if has_pre_extra:
                    pre_extra_raw = row[header_to_idx["pre_extra"]].strip()
                    if pre_extra_raw:
                        try:
                            pre_extra = json.loads(pre_extra_raw)
                            if isinstance(pre_extra, dict) and "label" in pre_extra:
                                annotations = (
                                    pre_extra.get("label", {}).get("3D", []) or []
                                )
                            elif isinstance(pre_extra, dict) and "annotations" in pre_extra:
                                annotations = pre_extra.get("annotations", []) or []
                            elif isinstance(pre_extra, list):
                                annotations = pre_extra
                            else:
                                annotations = []

                            for obj in annotations:
                                pos = obj.get("position", {})
                                size = obj.get("size", {})
                                rot_dict = obj.get("rotation", {})
                                attr = obj.get("attribute", {})

                                x = pos.get("x", 0.0)
                                y = pos.get("y", 0.0)
                                z = pos.get("z", 0.0)

                                # size could be list-like
                                try:
                                    l, w, h = float(size[0]), float(size[1]), float(size[2])
                                except Exception:
                                    l, w, h = 0.0, 0.0, 0.0

                                rot = rot_dict.get("phi", 0.0)
                                cls_name = attr.get("type", obj.get("type"))
                                track_id = attr.get("id")
                                velocity_val = attr.get("velocity", 0.0)

                                vx = float(velocity_val) * float(np.cos(rot))
                                vy = float(velocity_val) * float(np.sin(rot))
                                vz = 0.0

                                score = obj.get("score", 1.0)
                                box = [x, y, z, l, w, h, rot, vx, vy, vz]

                                # NOTE: 对齐 origin/muyun_dev：labeled.txt 分支仅转换中心点
                                if ref_frame == "ego" and lidar_to_ego is not None:
                                    box_array = np.array([x, y, z, 1.0], dtype=np.float32)
                                    box_transformed = lidar_to_ego @ box_array
                                    box[:3] = box_transformed[:3].tolist()

                                boxes.append(box)
                                names.append(cls_name)
                                track_ids.append(track_id if track_id else -1)
                                scores.append(score)
                        except Exception as e:
                            print(f"⚠️ 解析pre_extra失败: {e}")

                # optional lidar_pose from json file if exists (same as dataset behavior)
                try:
                    json_file = osp.join(fragment_path, "3D_OD/lidar", f"{processed_timestamp}.json")
                    if osp.exists(json_file):
                        with open(json_file, "r", encoding="utf-8") as jf:
                            json_data = json.load(jf)
                        od_data = json_data.get("3d_od", {})
                        lidar_pose = od_data.get("lidar_pose", None)
                        if lidar_pose and isinstance(lidar_pose, (list, tuple)) and len(lidar_pose) == 7:
                            record["lidar_pose"] = lidar_pose
                        lv = od_data.get("lidar_velocity", None)
                        if isinstance(lv, dict):
                            record["lidar_velocity"] = [
                                float(lv.get("vx", 0.0)),
                                float(lv.get("vy", 0.0)),
                                float(lv.get("vz", 0.0)),
                            ]
                except Exception:
                    pass

                data_info = _build_data_info(
                    processed_timestamp,
                    fragment_name,
                    fragment_path,
                    cam_list,
                    boxes,
                    names,
                    track_ids,
                    scores,
                    record,
                    camera_configs,
                    plate,
                )
                data_list.append(data_info)

    else:
        json_files = sorted([f for f in os.listdir(json_dir) if f.endswith(".json")])
        for json_file in json_files:
            try:
                raw_timestamp = int(json_file.replace(".json", ""))

                frame_timestamp = raw_timestamp
                frame_dir = osp.join(fragment_path, f"frames/{frame_timestamp}")
                if not osp.exists(frame_dir):
                    frame_timestamp = raw_timestamp // 1000
                    frame_dir = osp.join(fragment_path, f"frames/{frame_timestamp}")
                processed_timestamp = frame_timestamp

                image_exists = False
                for cam_id in cam_list:
                    image_path = osp.join(frame_dir, f"images/{cam_id}/cam.jpg")
                    if osp.exists(image_path):
                        image_exists = True
                        break
                if not image_exists:
                    continue

                json_path = osp.join(json_dir, json_file)
                with open(json_path, "r", encoding="utf-8") as f:
                    json_data = json.load(f)

                boxes, names, track_ids, scores, lidar_pose, lidar_velocity = parse_3d_annotations_from_json(
                    json_data, ref_frame=ref_frame, lidar_to_ego=lidar_to_ego
                )
                record = {"timestamp": raw_timestamp, "datasetId": 0, "argType": 0}
                if lidar_pose is not None:
                    record["lidar_pose"] = lidar_pose
                if lidar_velocity is not None:
                    record["lidar_velocity"] = lidar_velocity

                data_info = _build_data_info(
                    processed_timestamp,
                    fragment_name,
                    fragment_path,
                    cam_list,
                    boxes,
                    names,
                    track_ids,
                    scores,
                    record,
                    camera_configs,
                    plate,
                )
                data_list.append(data_info)
            except Exception as e:
                print(f"⚠️ 处理JSON文件失败 {json_file}: {e}")

    return data_list


def process_single_fragment(fragment_name, data_root, cam_list, ref_frame, use_labeled_txt):
    """处理单个fragment的函数，用于多进程"""
    fragment_path = osp.join(data_root, fragment_name)
    config_file_path = osp.join(fragment_path, "car_config_RFU.txt")
    if not osp.exists(config_file_path):
        config_file_path = osp.join(fragment_path, "car_config.txt")
    ann_file_path = osp.join(fragment_path, "labeled.txt")

    try:
        camera_configs, plate, lidar_to_ego_matrix, lidar_to_ego_vec = load_camera_configs(
            config_file_path, ref_frame=ref_frame, fragment_name=fragment_name
        )
    except Exception as e:
        return {
            "fragment_name": fragment_name,
            "success": False,
            "error": f"load_camera_configs failed: {e}",
            "data_list": [],
            "camera_configs": None,
            "plate": None,
            "lidar_to_ego_vec": None,
        }

    if not camera_configs:
        return {
            "fragment_name": fragment_name,
            "success": False,
            "error": "no camera configs",
            "data_list": [],
            "camera_configs": None,
            "plate": None,
            "lidar_to_ego_vec": None,
        }

    fragment_data_list = load_fragment_annotations(
        ann_file_path,
        fragment_path,
        fragment_name,
        cam_list,
        camera_configs,
        plate,
        ref_frame=ref_frame,
        lidar_to_ego=lidar_to_ego_matrix,
        use_labeled_txt=use_labeled_txt,
    )

    return {
        "fragment_name": fragment_name,
        "success": True,
        "error": None,
        "data_list": fragment_data_list,
        "camera_configs": camera_configs,
        "plate": plate,
        "lidar_to_ego_vec": lidar_to_ego_vec,
    }


def create_baidugt_pkl(
    data_root,
    fragments_file,
    out_dir,
    split="train",
    cam_list=None,
    ref_frame="ego",
    use_labeled_txt=False,
    num_workers=None,
):
    """
    创建BaiduGT数据集的PKL文件（多进程版本）

    Args:
        data_root: 数据集根目录
        fragments_file: 片段列表文件路径
        out_dir: PKL文件输出目录
        split: 数据集划分（train/val/test）
        cam_list: 相机列表，默认使用6V配置
        ref_frame: 参考坐标系（ego/lidar）
        use_labeled_txt: 是否使用labeled.txt
        num_workers: 进程数，默认为CPU核心数
    """
    if cam_list is None:
        cam_list = DEFAULT_CAM_LIST_6V

    if num_workers is None:
        num_workers = cpu_count()

    print(f"\n{'='*80}")
    print(f"开始生成 {split} 数据集的PKL文件（多进程模式，进程数：{num_workers}）")
    print(f"{'='*80}\n")

    fragments = load_fragments_from_file(fragments_file)
    if not fragments:
        print("❌ 没有找到任何片段，退出")
        return

    print(f"📂 共找到 {len(fragments)} 个片段")
    print(f"🔧 配置参数：ref_frame={ref_frame}, use_labeled_txt={use_labeled_txt}")
    print(f"📷 相机列表：{cam_list}\n")

    process_func = partial(
        process_single_fragment,
        data_root=data_root,
        cam_list=cam_list,
        ref_frame=ref_frame,
        use_labeled_txt=use_labeled_txt,
    )

    all_data_infos = []
    all_fragment_camera_configs = {}
    all_fragment_plate = {}
    all_fragment_lidar_to_ego = {}

    print("🚀 开始多进程处理...\n")
    failed_fragments = []

    with Pool(processes=num_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_func, fragments),
            total=len(fragments),
            desc="处理片段",
            unit="fragment",
        ):
            fragment_name = result["fragment_name"]
            if result["success"]:
                all_data_infos.extend(result["data_list"])
                all_fragment_camera_configs[fragment_name] = result["camera_configs"]
                all_fragment_plate[fragment_name] = result["plate"]
                if result["lidar_to_ego_vec"] is not None:
                    all_fragment_lidar_to_ego[fragment_name] = result["lidar_to_ego_vec"]
            else:
                failed_fragments.append((fragment_name, result["error"]))

    if failed_fragments:
        print(f"\n⚠️  失败的片段（{len(failed_fragments)}个）：")
        for fname, error in failed_fragments[:10]:
            print(f"   - {fname}: {error}")
        if len(failed_fragments) > 10:
            print(f"   ... 还有 {len(failed_fragments) - 10} 个失败片段")
        print()

    print(f"✅ 成功处理 {len(fragments) - len(failed_fragments)}/{len(fragments)} 个片段")
    print(f"📝 共获得 {len(all_data_infos)} 个样本\n")

    print("🔄 按时间戳排序...")
    all_data_infos = sorted(all_data_infos, key=lambda e: e["timestamp"])

    os.makedirs(out_dir, exist_ok=True)
    out_file = osp.join(out_dir, f"baidugt_{split}_infos.pkl")

    pkl_data = {
        "data_infos": all_data_infos,
        "fragment_camera_configs": all_fragment_camera_configs,
        "fragment_plate": all_fragment_plate,
        "fragment_lidar_to_ego": all_fragment_lidar_to_ego,
        "metadata": {
            "cam_list": cam_list,
            "ref_frame": ref_frame,
            "num_samples": len(all_data_infos),
            "num_fragments": len(fragments),
            "num_failed_fragments": len(failed_fragments),
            "class_names": CLASS_NAMES,
            "has_lidar_velocity": True,
        },
    }

    print(f"💾 保存PKL文件到 {out_file}...")
    with open(out_file, "wb") as f:
        pickle.dump(pkl_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n{'='*80}")
    print("✅ PKL文件生成成功！")
    print(f"{'='*80}")
    print(f"📁 输出文件: {out_file}")
    print(f"📊 样本总数: {len(all_data_infos)}")
    print(f"📂 成功片段: {len(fragments) - len(failed_fragments)}/{len(fragments)}")
    print(f"📷 相机数量: {len(cam_list)}")
    print(f"🎯 参考坐标系: {ref_frame}")
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="创建BaiduGT数据集的PKL文件（支持多进程加速）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=str, required=True, help="数据集根目录")
    parser.add_argument("--fragments", type=str, required=True, help="片段列表文件路径")
    parser.add_argument("--out-dir", type=str, required=True, help="PKL文件输出目录")
    parser.add_argument(
        "--split", type=str, default="train", choices=["train", "val", "test"], help="数据集划分"
    )
    parser.add_argument(
        "--cam-list", type=str, nargs="+", default=None, help="相机列表，默认使用6V配置"
    )
    parser.add_argument(
        "--ref-frame", type=str, default="ego", choices=["ego", "lidar"], help="参考坐标系"
    )
    parser.add_argument(
        "--use-labeled-txt",
        action="store_true",
        help="使用 labeled.txt(pre_extra) 解析 3D 标注（默认禁用；建议仅在质量确认后开启）",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help=f"进程数，默认使用CPU核心数（当前系统：{cpu_count()}核）",
    )
    args = parser.parse_args()

    create_baidugt_pkl(
        data_root=args.data_root,
        fragments_file=args.fragments,
        out_dir=args.out_dir,
        split=args.split,
        cam_list=args.cam_list,
        ref_frame=args.ref_frame,
        use_labeled_txt=args.use_labeled_txt,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
