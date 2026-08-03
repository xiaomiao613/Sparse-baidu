import warnings
warnings.filterwarnings('ignore')
import os
import argparse
import math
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
from mmcv.parallel import scatter, DataContainer
from mmcv.cnn.utils.flops_counter import add_flops_counting_methods

from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from projects.mmdet3d_plugin.datasets.utils_for_undist_7cam import draw_lidar_bbox3d
from torch.utils.data import Subset
import cv2
import copy
import colorsys

import json

# Track-id consistent coloring (BGR for cv2).
# Old fixed palette (len=20) caused many ID collisions and "similar" colors on BEV.
# Use a larger, vivid palette + stable hashing so different IDs get different colors.
def _generate_distinct_bgr_palette(n, seed=0.13):
    """Generate a palette with large perceptual separation (CIELAB greedy farthest)."""
    n = int(max(1, n))

    # --- sRGB -> CIELAB (D65) helpers (numpy-free; only floats) ---
    def _srgb_to_linear(u):
        u = float(u)
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

    def _rgb_to_xyz(r, g, b):
        r = _srgb_to_linear(r)
        g = _srgb_to_linear(g)
        b = _srgb_to_linear(b)
        # sRGB D65
        x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
        y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
        z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
        return x, y, z

    def _f(t):
        # CIE Lab helper
        delta = 6.0 / 29.0
        return t ** (1.0 / 3.0) if t > delta ** 3 else (t / (3 * delta ** 2) + 4.0 / 29.0)

    def _xyz_to_lab(x, y, z):
        # D65 reference white (Xn, Yn, Zn) for sRGB
        xn, yn, zn = 0.95047, 1.00000, 1.08883
        fx, fy, fz = _f(x / xn), _f(y / yn), _f(z / zn)
        L = 116.0 * fy - 16.0
        a = 500.0 * (fx - fy)
        b = 200.0 * (fy - fz)
        return L, a, b

    def _bgr_to_lab(bgr):
        b, g, r = bgr
        x, y, z = _rgb_to_xyz(r / 255.0, g / 255.0, b / 255.0)
        return _xyz_to_lab(x, y, z)

    # --- candidate generation (deterministic) ---
    # Build a reasonably large candidate set, then pick n colors by maximizing
    # the minimum distance in Lab space.
    cand = []
    # Use a dense hue sweep with a few (S,V) combos biased to vivid/bright.
    s_vals = (0.75, 0.90, 1.00)
    v_vals = (0.80, 0.92, 1.00)
    hue_steps = max(64, min(720, n * 6))
    for si, s in enumerate(s_vals):
        for vi, v in enumerate(v_vals):
            # small deterministic jitter to avoid periodic collisions
            base = (seed + 0.07 * si + 0.11 * vi) % 1.0
            for k in range(hue_steps):
                h = (base + k / float(hue_steps)) % 1.0
                r, g, b = colorsys.hsv_to_rgb(h, s, v)
                cand.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR

    # Remove near-duplicates (by exact value)
    seen = set()
    cand_u = []
    for c in cand:
        if c not in seen:
            seen.add(c)
            cand_u.append(c)
    cand = cand_u

    cand_lab = [_bgr_to_lab(c) for c in cand]

    # --- greedy farthest point sampling in Lab ---
    # Start with a vivid red-ish color to stabilize across runs.
    start = (0, 0, 255)  # BGR red
    # pick the candidate closest to start (avoid start missing due to HSV quantization)
    sL, sa, sb = _bgr_to_lab(start)
    best0 = 0
    best0d = 1e18
    for i, (L, a, b) in enumerate(cand_lab):
        d = (L - sL) ** 2 + (a - sa) ** 2 + (b - sb) ** 2
        if d < best0d:
            best0d = d
            best0 = i

    selected = [cand[best0]]
    selected_lab = [cand_lab[best0]]

    # min squared distance to selected set, maintained incrementally
    min_d2 = [1e18] * len(cand)
    for i, (L, a, b) in enumerate(cand_lab):
        L0, a0, b0 = selected_lab[0]
        min_d2[i] = (L - L0) ** 2 + (a - a0) ** 2 + (b - b0) ** 2

    for _ in range(1, n):
        # pick candidate with maximal min-distance
        best = -1
        best_d = -1.0
        for i, d in enumerate(min_d2):
            if d > best_d:
                best_d = d
                best = i
        if best < 0:
            break
        selected.append(cand[best])
        Ls, as_, bs_ = cand_lab[best]
        # update min distances
        for i, (L, a, b) in enumerate(cand_lab):
            d = (L - Ls) ** 2 + (a - as_) ** 2 + (b - bs_) ** 2
            if d < min_d2[i]:
                min_d2[i] = d

    # In case we couldn't fill (shouldn't happen), pad by cycling.
    if len(selected) < n:
        selected = (selected * (n // len(selected) + 1))[:n]
    return selected

def _track_id_to_bgr(track_id, palette):
    # 32-bit hash (Knuth multiplicative hashing) -> stable palette index.
    tid = int(track_id)
    idx = ((tid & 0xFFFFFFFF) * 2654435761) & 0xFFFFFFFF
    return palette[idx % len(palette)]

# Initialized after argparse (allows --palette-size / env override).
COLOR_PALETTE = None
def create_sample_from_camera_params():
    """直接从相机参数构造新样本"""

    # 加载相机参数
    # 选择相机标定文件（默认新场景），其他路径保留注释方便切换
    #cam_json_path = '/defaultShare/wangbin/bev/20251218_1/changsha_cam_1.json'
    cam_json_path = '/wangbin/Sparse4D_2D/changsha_cam_new.json'
    # cam_json_path = '/xiaotong/Sparse4D_2D/version2/xiamen_cam.json'
    # cam_json_path = '/xiaotong/Sparse4D_2D/version2/changsha_cam.json'
    # cam_json_path = '/xiaotong/Sparse4D_2D/version2/data/hongkong/hongkong_cams.json'
    # cam_json_path = '/defaultShare/wangbin/bev/Sparse4D_2D/nuScense_cam.json'

    with open(cam_json_path, 'r', encoding='utf-8') as f:
        txt = f.read()
        try:
            camera_params = json.loads(txt)
        except json.JSONDecodeError:
            # 兼容全角括号的旧标定文件
            camera_params = json.loads(txt.replace('｛', '{').replace('｝', '}'))

    # 相机名称到索引的映射（按照原始样本的顺序）
    cam_name_to_idx = {
        'CAM_BACK': 3,
        'CAM_BACK_LEFT': 4,
        'CAM_BACK_RIGHT': 6 ,
        'CAM_FRONT': 0,
        'CAM_FRONT_LEFT': 2,
        'CAM_FRONT_LONG': 1,
        'CAM_FRONT_RIGHT' :5, 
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

        # 构造图像文件名（基于相机名称）——默认新场景，其余保留注释便于切换
        # image_root = '/defaultShare/wangbin/bev/20251218_1'
        # image_root = '/defaultShare/wangbin/bev/1023_changsha'
        image_root = '/defaultShare/wangbin/bev/1215_changsha'
        # image_root = '/xiaotong/baidugt/xiamen'
        # image_root = '/xiaotong/Sparse4D_2D/version2/data/hongkong'
        # image_root = '/defaultShare/wangbin/bev/nuScense_baiduGT'

        img_filename = f'{image_root}/{cam_name}/frame_000001.png'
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

        # 获取 sensor2ego 变换矩阵 (cam2lidar)
        sensor2ego = np.array(cam_info["sensor2ego"])

        # 计算 lidar2cam (ego2sensor) = cam2lidar 的逆
        lidar2cam_matrix = np.linalg.inv(sensor2ego)
        lidar2cam.append(lidar2cam_matrix)

        # 计算 lidar2img = K @ [I|0] @ lidar2cam
        # 正确的方法：构建3x4投影矩阵 [K|0]
        projection_matrix_3x4 = np.zeros((3, 4))
        projection_matrix_3x4[:3, :3] = K

        # lidar2img = projection_matrix_3x4 @ lidar2cam (3x4 @ 4x4 = 3x4)
        lidar2img_3x4 = projection_matrix_3x4 @ lidar2cam_matrix

        # 转换为4x4齐次坐标矩阵
        lidar2img_matrix = np.eye(4)
        lidar2img_matrix[:3, :] = lidar2img_3x4
        lidar2img.append(lidar2img_matrix)

    # 构造完整的样本
    new_sample = {
        # 'sample_idx': '1754809255200029',
        'timestamp': 1754809255200.0288,
        'img_filename': img_filenames,
        'lidar2global': np.array([
            [ 9.99999994e-01, -1.20792651e-05,  1.12066181e-04, -2.40801065e-03],
            [ 1.20922604e-05,  9.99999993e-01, -1.15960740e-04,  2.79203872e-03],
            [-1.12064779e-04,  1.15962094e-04,  9.99999987e-01, -1.05429697e-03],
            [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
        ]),
        'lidar2img': lidar2img,
        'cam_intrinsic': cam_intrinsic,
        'lidar2cam': lidar2cam
    }

    return new_sample

from mmdet.datasets.pipelines import Compose
test_pipeline_cfg = [
    dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
    dict(type="ResizeCropImage", size=(704, 352)),  # 使用中心裁剪版本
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

gpu_id = 0  # 手动指定 GPU id

# 显存优化选项
max_frames_env = os.environ.get("MAX_FRAMES")
max_frames = int(max_frames_env) if max_frames_env else None  # 可设为整数限制最大帧数，比如 50；None 表示不限制

#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT"
#config = "sparse4dv3_main"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704"
#config = "sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_depth_7V_nuScenseOnly"
#config = "sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl"
config = "L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl"

#checkpoint = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl/iter_544530.pth"
checkpoint = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl/iter_229451.pth"
#checkpoint = "/wangbin/sparse4d_2d_7V/work_dir/sparse4dv3_r50.pth"
#checkpoint = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_depth_7V_nuScenseOnly/iter_68280.pth"
#checkpoint = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V/before_depth_branch/iter_291690.pth"
#checkpoint = "/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/iter_27375.pth"
#checkpoint = "/defaultShare/wangbin/bev/Sparse4D_2D/work_dirs/251203/iter_291690.pth"
#checkpoint = "/defaultShare/wangbin/bev/Sparse4D_2D/work_dirs/iter_178815.pth"

cfg = Config.fromfile(f"projects/configs/{config}.py")
#cfg = Config.fromfile(f"/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V/before_depth_branch/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V.py")
#cfg = Config.fromfile(f"/defaultShare/wangbin/bev/Sparse4D_2D/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT.py")
# IMPORTANT: xiamen data has 7 cameras, but default config has num_cams=9
# We need to set num_cams to 7 in the deformable_model configuration
# This is similar to how the old model uses xiamen.py with num_cams=7
cfg.model['head']['deformable_model']['num_cams'] = 7
class_names = list(getattr(cfg, "class_names", []) or [])

img_norm_mean = np.array(cfg.img_norm_cfg["mean"])
img_norm_std = np.array(cfg.img_norm_cfg["std"])
vis_thr = 0.35  # 置信度可视化阈值，需与实例 ID 分配阈值保持一致

# Visualization output directory (images + optional xlsx log)
OUTPUT_DIR = "/wangbin/Sparse4D_2D/vis_output/version3/epoch59"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--bev-range",
    "--bev_range",
    type=float,
    default=float(os.environ.get("BEV_RANGE", 120)),
    help="BEV radius in meters (visible x,y in [-R,+R]; smaller => zoom in).",
)
parser.add_argument(
    "--save-log",
    "--save_log",
    "--sava_log",
    "--sava-log",
    type=str,
    default=None,
    help="Write tracking log to xlsx: all/person/car (threshold=vis_thr).",
)
parser.add_argument(
    "--save-log-path",
    "--save_log_path",
    type=str,
    default=None,
    help="Output xlsx path for --save_log. Default: ai/260104_person_track/changsha_{mode}_track.xlsx",
)
parser.add_argument(
    "--video-name",
    "--video_name",
    type=str,
    default=os.environ.get("VIDEO_NAME", "changsha"),
    help="video_name field in xlsx (default: changsha).",
)
parser.add_argument(
    "--palette-size",
    "--palette_size",
    type=int,
    default=int(os.environ.get("PALETTE_SIZE", 256)),
    help="How many distinct colors to pre-generate for track-id visualization (default: 256).",
)
parser.add_argument(
    "--velocity",
    type=str,
    default=os.environ.get("VELOCITY_MODE", "inference"),
    choices=("inference", "difference"),
    help="vx/vy source: inference=model output; difference=finite-difference by track_id.",
)
parser.add_argument(
    "--fps",
    type=float,
    default=float(os.environ.get("FPS", 22.0)),
    help="Frame rate used to advance timestamps (default: 22).",
)
args, _unknown = parser.parse_known_args()
bev_range = float(args.bev_range)  # 米，越小越“放大”BEV 框
print(f"[vis] bev_range(radius)={bev_range}")
COLOR_PALETTE = _generate_distinct_bgr_palette(args.palette_size)
velocity_mode = str(args.velocity).strip().lower()
fps = float(args.fps)
if fps <= 0:
    raise ValueError(f"--fps must be > 0 (got {fps})")
print(f"[vis] velocity={velocity_mode} fps={fps}")

def _normalize_save_log_mode(mode):
    if mode is None:
        return None
    s = str(mode).strip().lower()
    if s in ("", "0", "false", "none", "off", "no"):
        return None
    return s

save_log_mode = _normalize_save_log_mode(args.save_log)
video_name = str(args.video_name)
save_log_path = args.save_log_path
if save_log_mode and save_log_mode != "all":
    valid_classes = {str(n).lower() for n in class_names}
    if save_log_mode not in valid_classes:
        raise ValueError(
            f"--save_log must be one of: all/{'/'.join(sorted(valid_classes))} (got {save_log_mode!r})"
        )
if save_log_mode and not save_log_path:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_log_path = os.path.join(
        OUTPUT_DIR,
        f"{video_name}_{save_log_mode}_track.xlsx",
    )

class _XlsxTrackLogger:
    HEADER = [
        "video_name",
        "track_id",
        "frame_id",
        "cur_timestamps",
        "cur_distance",
        "av_speed",
        "steering_wheel_angle",
        "cur_speed",
    ]

    def __init__(self, path):
        import openpyxl

        self.path = path
        self.wb = openpyxl.Workbook()
        self.ws = self.wb.active
        self.ws.title = "Sheet1"
        self.ws.append(self.HEADER)
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def append_row(
        self,
        video_name,
        track_id,
        frame_id,
        cur_timestamps,
        x,
        y,
        vx,
        vy,
        steering_wheel_angle=0.0,
    ):
        cur_distance = f"[{x:.5f}, {y:.5f}]"
        cur_speed = f"[{vx:.1f}, {vy:.1f}]"
        av_speed = float(math.sqrt(vx * vx + vy * vy))
        self.ws.append(
            [
                str(video_name),
                int(track_id),
                int(frame_id),
                str(cur_timestamps),
                cur_distance,
                float(f"{av_speed:.5f}"),
                float(steering_wheel_angle),
                cur_speed,
            ]
        )

    def save(self):
        self.wb.save(self.path)


def _timestamp_to_seconds(ts_val: float) -> float:
    """Heuristic conversion to seconds for diff-velocity.

    - seconds: ~1e9 (epoch seconds) or smaller
    - milliseconds: ~1e12 (epoch ms)
    - microseconds: ~1e15 (epoch us)
    """
    ts = float(ts_val)
    if ts > 1.0e14:  # microseconds
        return ts / 1.0e6
    if ts > 1.0e11:  # milliseconds
        return ts / 1.0e3
    return ts

## build model
model = build_detector(cfg.model)
model = model.cuda(gpu_id)
_ = model.load_state_dict(torch.load(checkpoint)["state_dict"], strict=False)

model = model.eval()



# 基础样本与帧时序设置
base_sample = create_sample_from_camera_params()
base_timestamp = float(base_sample["timestamp"])
frame_interval_ms = 1000.0 / fps  # fps -> 每帧间隔（毫秒）

# 仅在序列开始时重置一次时序缓存
model.head.instance_bank.reset()

# cross and complex road index 1187  2970  4167 3830
## build dataloader




frame_iter = range(16000) if max_frames is None else range(max_frames)
track_logger = _XlsxTrackLogger(save_log_path) if save_log_mode else None
if track_logger is not None:
    print(f"[vis] save_log={save_log_mode} -> {save_log_path} (save every frame)")

prev_xy_by_id = {}  # track_id -> (x, y, t_sec)
_warned_no_instance_id_for_diff = False

try:
    for idx in frame_iter:
        print(f"current img is {idx}")
    # 只处理 idx >= 600 且 idx % 100 == 1 的情况（如 601, 701, 801, 901...）
    # if  idx % 100 != 1:
    #     continue
    #构造当前idx的样本
        current_sample = copy.deepcopy(base_sample)
        # 更新时间戳：每一帧在 22 FPS 下递增
        # 更新时间戳：22FPS 递增，驱动 InstanceBank 做时序投影
        cur_timestamp_ms = base_timestamp + idx * frame_interval_ms
        current_sample["timestamp"] = cur_timestamp_ms
        cur_timestamp_sec = _timestamp_to_seconds(cur_timestamp_ms)
    # 更新每个相机的图像文件名（不关心后缀，jpg/png 都可以）:
    # frame_000001.xxx -> frame_{idx+1:06d}.xxx
        current_sample["img_filename"] = [
            path.replace("frame_000001", f"frame_{idx+1:06d}")
            for path in current_sample["img_filename"]
        ]
        # 通过 pipeline 构造成模型所需的数据格式
        data = test_pipeline(current_sample)
    # Make img_metas match the shape returned by a dataloader
    # (list over batch, each containing a list of view metas).
    # Without this, mmcv.scatter turns the meta dict into a string and
    # instance_bank.get() fails with "string indices must be integers".
        if "img_metas" in data:
            meta = (
                data["img_metas"].data
                if isinstance(data["img_metas"], DataContainer)
                else data["img_metas"]
            )
            data["img_metas"] = meta if isinstance(meta, list) else [meta]
        keys_to_batch = [
            "timestamp",
            "projection_mat",
            "cam_distortion",
            "lidar2cam",
            "image_wh",
            "cam_intrinsic",
        ]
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
        #
        data = scatter(data, [gpu_id])[0]

    # data["img"] = data["img"].unsqueeze(0)
    # --- Anchor Visualization ---
        data["img"] = data["img"].unsqueeze(0)

        raw_imgs = data["img"][0].permute(0, 2, 3, 1).detach().cpu().numpy()
    # raw_imgs = data["img"].permute(0, 2, 3, 1).cpu().numpy()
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



    ## Forward Image Encoder
        feature_maps = model.extract_feat(data["img"], metas=data)

    # import pdb
    # pdb.set_trace()
    ## Forward Sparse4D Decoder Layers（保留时序缓存，不再每帧 reset）
        model_outs = model.head(feature_maps, data)


    # --- Detection Results Visualization ---
        pred_bbox3d = model.head.decoder.decode_box(model_outs["prediction"][-1][0])
        cls_prob = model_outs["classification"][-1][0].sigmoid()
        confidence, pred_labels = cls_prob.max(dim=-1)
        mask = confidence > vis_thr
        num_det = int(mask.sum())

        instance_ids = None
        instance_texts = None
        colors = [(0, 255, 0)] * max(num_det, 1)
        if "instance_id" in model_outs:
            ids_tensor = model_outs["instance_id"][0][mask]
            instance_ids = ids_tensor.detach().cpu().tolist()
            if num_det > 0:
                colors = [_track_id_to_bgr(tid, COLOR_PALETTE) for tid in instance_ids]

        if num_det > 0:
            pred_label_ids = pred_labels[mask].detach().cpu().tolist()
            label_names = [
                (class_names[int(cid)] if int(cid) < len(class_names) else f"cls{int(cid)}")
                for cid in pred_label_ids
            ]
            if instance_ids is not None:
                instance_texts = [
                    f"ID:{int(tid)} {name}" for tid, name in zip(instance_ids, label_names)
                ]
            else:
                instance_texts = label_names

        left_panel_items = None
        if num_det > 0:
            box_np = pred_bbox3d[mask].detach().cpu().numpy()
            # Decide vx/vy per detection (for both panel + xlsx), and update diff-cache once per frame.
            vel_xy = []
            if velocity_mode == "difference":
                if instance_ids is None:
                    if not _warned_no_instance_id_for_diff:
                        print(
                            "[vis][warn] --velocity=difference requires instance_id; falling back to inference."
                        )
                        _warned_no_instance_id_for_diff = True
                    vel_xy = [
                        (float(box_np[j, 7]), float(box_np[j, 8]))
                        for j in range(num_det)
                    ]
                else:
                    updates = {}
                    for j in range(num_det):
                        tid = int(instance_ids[j])
                        x, y = float(box_np[j, 0]), float(box_np[j, 1])
                        prev = prev_xy_by_id.get(tid)
                        if prev is None:
                            vx, vy = 0.0, 0.0
                        else:
                            px, py, pt = prev
                            dt = float(cur_timestamp_sec - pt)
                            if dt > 1.0e-6:
                                vx = (x - float(px)) / dt
                                vy = (y - float(py)) / dt
                            else:
                                vx, vy = 0.0, 0.0
                        vel_xy.append((vx, vy))
                        updates[tid] = (x, y, cur_timestamp_sec)
                    prev_xy_by_id.update(updates)
            else:
                vel_xy = [
                    (float(box_np[j, 7]), float(box_np[j, 8]))
                    for j in range(num_det)
                ]

            left_panel_items = []
            for j in range(num_det):
                tid = int(instance_ids[j]) if instance_ids is not None else -1
                name = label_names[j] if j < len(label_names) else "unknown"
                x, y = float(box_np[j, 0]), float(box_np[j, 1])
                vx, vy = vel_xy[j] if j < len(vel_xy) else (0.0, 0.0)
                left_panel_items.append(
                    (
                        colors[j] if j < len(colors) else (0, 255, 0),
                        f"ID:{tid} {name}  vx:{vx:+.2f} vy:{vy:+.2f}  x:{x:+.2f} y:{y:+.2f}",
                    )
                )

            if track_logger is not None:
                if save_log_mode == "all":
                    keep_js = range(num_det)
                else:
                    keep_js = [
                        j for j in range(num_det) if label_names[j].lower() == save_log_mode
                    ]
                # timestamp string in seconds with 3 decimals (match sample file)
                cur_ts_val = float(cur_timestamp_ms)
                cur_ts_sec = cur_ts_val / 1000.0 if cur_ts_val > 1.0e10 else cur_ts_val
                cur_ts_str = f"{cur_ts_sec:.3f}"
                for j in keep_js:
                    tid = int(instance_ids[j]) if instance_ids is not None else -1
                    x, y = float(box_np[j, 0]), float(box_np[j, 1])
                    yaw_rad = float(box_np[j, 6])
                    yaw_deg = float(yaw_rad * 180.0 / math.pi)
                    vx, vy = vel_xy[j] if j < len(vel_xy) else (0.0, 0.0)
                    track_logger.append_row(
                        video_name=video_name,
                        track_id=tid,
                        frame_id=idx,
                        cur_timestamps=cur_ts_str,
                        x=x,
                        y=y,
                        vx=vx,
                        vy=vy,
                        # Use this field to store object heading (deg), consistent with BEV yaw.
                        steering_wheel_angle=yaw_deg,
                    )

        img_det = draw_lidar_bbox3d(
            pred_bbox3d[mask],
            new_imgs,
            data["lidar2cam"][0],
            data["cam_intrinsic"][0],
            color=colors,
            instance_ids=instance_ids,
            instance_texts=instance_texts,
            text=False,  # BEV 上不叠字；文字信息放到 BEV 左侧 panel
            img_thickness=2,
            img_draw_ids=True,
            img_font_scale=0.95,
            img_font_thickness=2,
            left_panel_items=left_panel_items,
            left_panel_title=f"ID / cls / vx vy ({velocity_mode}) / x y (ego)",
            bev_range=bev_range,
        )
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.imsave(
            f"{OUTPUT_DIR}/detection{idx}.png",
            img_det.astype(np.uint8),
        )
        print(
            f"Saved detection visualization -> {OUTPUT_DIR}/detection{idx}.png"
        )

        if track_logger is not None:
            track_logger.save()

        # 释放中间变量，防止显存累积
        del data, feature_maps, model_outs, pred_bbox3d, confidence, mask, num_det, img_det, raw_imgs, new_imgs
        torch.cuda.empty_cache()
finally:
    if track_logger is not None:
        track_logger.save()
        print(f"[vis] saved xlsx -> {save_log_path}")
