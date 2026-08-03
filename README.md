# 百度数据集 3D 目标检测项(依赖2d辅助收敛与特征聚合)

## 1. 项目定位

本仓库继承自 **Sparse4D V3**，保留了原始 Sparse4D 的多视图图像主干、FPN、多阶段稀疏实例解码、InstanceBank 时序缓存、3D 检测与跟踪框架，并针对百度采集数据增加了以下能力：

- 读取百度 fragment 目录、车辆标定、PCD 点云、3D JSON 标注和多相机 2D XML 标注。
- 将百度原始数据预处理为训练可直接读取的 `.pkl` 索引文件。
- 支持 `lidar` 或 `ego` 参考坐标系，主配置使用 `ego/cam2ego`。
- 支持 6、7、9 相机配置；当前 L20 主配置使用 6 相机：`cam0 cam1 cam8 cam9 cam10 cam11`。
- 增加百度专用 Dataset、图像/点云 Pipeline 和输出适配器。
- 增加 2D YOLOX 辅助监督、LiDAR 投影深度监督和畸变感知的多视图特征聚合。
- 增加可选 EVA02 图像主干、渐进式 3D 旋转增强 Hook、ONNX 时序部署与可视化脚本。

当前推荐入口配置是：

```text
projects/configs/L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py
```

该配置的核心组合为：

```text
ResNet-50 + FPN
    -> Sparse4DAuxBbox2d
       |- Sparse4DHead：稀疏时序 3D 检测/跟踪
       |- RMYOLOXHead：逐相机 2D 辅助监督
       `- DenseDepthNet：多尺度深度辅助监督
    -> DeformableFeatureAggregationDist：考虑相机畸变的多视图特征采样
```
## 六视角检测效果
<p align="center">
  <img src="vis\six_cam_show.jpg" width="1000" alt="Cosmos six-view driving video demo">
</p>

<p align="center">
  <img src="vis\video.gif" width="1000" alt="Cosmos six-view driving video demo">
</p>

### [▶ 点击打开六视角 GIF 演示](vis\video.gif)

## 2. 文件格式说明：PKL、NPY 与 NPZ

需要先澄清三个容易混淆的格式：

| 格式 | 本项目中的用途 | 主要生成入口 |
|---|---|---|
| `.pkl` | 百度数据集训练/验证索引，保存样本路径、3D/2D 标注、标定和 fragment 元数据 | `tools/create_baidugt_pkl.py` |
| `.npy` | Sparse4D InstanceBank 的 K-means 初始 anchor | `projects/mmdet3d_plugin/datasets/baiduGT_pkl_anchor_mhr.py` |

因此，百度原始标注到训练数据的主要转换是 **原始目录/JSON/XML -> PKL**；从 PKL 生成的 anchor 实际是 **NPY**。
## 3. 总体数据流

```text
百度原始 fragment
  |- car_config_RFU.txt / car_config.txt      相机与 LiDAR 标定
  |- 3D_OD/lidar/<timestamp>.json            3D 框、速度、track_id、lidar_pose
  |- 2D_OD/<timestamp>/images/<cam>/cam.xml  新版 2D 框
  |- frames/<timestamp>/labels/<cam>/cam.xml 旧版 2D 框，作为回退
  |- frames/<timestamp>/images/<cam>/cam.jpg 多相机图像
  `- frames/<timestamp>/pointclouds/lidar_main/<timestamp>.pcd
                |
                | tools/create_baidugt_pkl.py
                v
data/baiduGT/baidugt_{train,val,test}_infos.pkl
                |
                | BaiduGT_Aux2dDataset
                v
LoadPcdPointsFromFile + PrepareImageInputs
                |
                |- PCD 投影 -> gt_depth
                |- 图像增强同步更新 K、projection_mat 和 2D 框
                `- BaiduGTSparse4DAdaptor -> Tensor/DataContainer
                v
Sparse4DAuxBbox2d
                |- 3D Sparse4D loss
                |- 2D YOLOX loss
                `- dense depth loss
```

## 4. 环境安装与训练测试

项目基于旧版 OpenMMLab 1.x 体系，建议在 Linux、CUDA 和 Python 3.8 环境中运行。

```bash
virtualenv mm_sparse4d --python=python3.8
source mm_sparse4d/bin/activate

pip install --upgrade pip
pip install -r requirement.txt
```

`requirement.txt` 中的主要版本为：

```text
torch==1.13.0+cu116
torchvision==0.14.0+cu116
mmcv_full==1.7.1
mmdet==2.28.2
numpy==1.23.5
```

百度流程还直接使用了若干未完整写入 `requirement.txt` 的依赖，应根据功能补装：

```bash
pip install open3d scikit-learn opencv-python pillow shapely
```

如果使用 EVA02 配置，还需要能提供 `mmpretrain.models.backbones.vision_transformer_eva02.ViTEVA02` 的兼容版本。

编译 Sparse4D 的 deformable aggregation CUDA 算子：

```bash
cd projects/mmdet3d_plugin/ops
python setup.py develop
```

### 启动训练-单 GPU

推荐直接调用 `tools/train.py`，避免仓库脚本中的服务器绝对路径：

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH}
export CUDA_VISIBLE_DEVICES=0

python tools/train.py \
  projects/configs/L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py \
  --work-dir work_dirs/L20_baidu_6v
```

### 启动训练-多 GPU

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH}
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PORT=28650

bash tools/dist_train.sh \
  projects/configs/L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py \
  4 \
  --work-dir work_dirs/L20_baidu_6v
```

注意：当前 `tools/dist_train.sh` 和 `tools/dist_test.sh` 写死了：

```text
/root/miniforge3/envs/sam_adapter/bin/python3
```

如果本机不是该环境，应先把脚本中的解释器改成当前环境的 `python`，或直接使用当前 Python 执行 `torch.distributed.launch`。

`local_train.sh` 还写死了 `CUDA_VISIBLE_DEVICES=0,1,2,3` 和服务器工作目录 `/defaultShare/.../ai/`，使用前同样需要修改。

### 12.3 只微调 2D 分支

仓库提供：

```text
sparse4d_finetune_bbox2d_only.py
train_2d_only.sh
```

它们用于冻结部分已有 3D 网络、重点优化 2D bbox 辅助分支。使用前仍需检查脚本内的配置名、checkpoint、GPU 和绝对输出路径。

### 测试与评估-单 GPU

```bash
export PYTHONPATH=$(pwd):${PYTHONPATH}
export CUDA_VISIBLE_DEVICES=0

python tools/test.py \
  projects/configs/L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py \
  work_dirs/L20_baidu_6v/latest.pth \
  --eval bbox \
  --out work_dirs/L20_baidu_6v/results.pkl
```

保存可视化结果可追加：

```bash
--show-dir work_dirs/L20_baidu_6v/vis
```

### 测试与评估-多 GPU

```bash
bash tools/dist_test.sh \
  projects/configs/L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py \
  work_dirs/L20_baidu_6v/latest.pth \
  4 \
  --eval bbox \
  --out work_dirs/L20_baidu_6v/results.pkl
```

不建议原样使用当前 `local_test.sh`：它除了写死 GPU/端口外，还会把原始 `$@` 再次追加到 `tools/test.py` 命令，可能重复传入 config 和 checkpoint。直接使用上面的命令更明确。

## 5. 训练前准备百度原始数据目录约定

`tools/create_baidugt_pkl.py` 以 fragment 列表为入口。列表文件每行写一个相对于 `--data-root` 的 fragment 名，空行和 `#` 注释行会被忽略。

示例：

```text
# data/baiduGT/fragments_train.txt
20250809_184816
20250810_140407
```

每个 fragment 预期结构如下：

```text
<data-root>/<fragment>/
|- car_config_RFU.txt               # 优先读取
|- car_config.txt                   # RFU 文件不存在时回退
|- labeled.txt                      # 可选；默认不用于生成 3D 标注
|- 3D_OD/
|  `- lidar/
|     |- <timestamp>.json
|     `- ...
|- 2D_OD/
|  `- <timestamp>/images/<cam_id>/cam.xml
`- frames/
   `- <processed_timestamp>/
      |- images/<cam_id>/cam.jpg
      |- labels/<cam_id>/cam.xml    # 旧版 2D 标注回退路径
      `- pointclouds/lidar_main/<processed_timestamp>.pcd
```

主配置使用的 11 个类别及索引如下：

| 索引 | 类别 |
|---:|---|
| 0 | `traffic_cone` |
| 1 | `crash_barrel` |
| 2 | `water_horse` |
| 3 | `road_pile` |
| 4 | `person` |
| 5 | `no_motor_bike` |
| 6 | `rider` |
| 7 | `car` |
| 8 | `bus` |
| 9 | `truck` |
| 10 | `engineering_truck` |

2D XML 的兼容映射包括：`pedestrian -> person`，`van -> car`，`bicycle/motorcycle/tricycle -> no_motor_bike`，`bicyclist/motorcyclist/tricyclist -> rider`。

## 6. 生成百度 PKL 索引

### 6.1 生成训练集和验证集

```bash
python tools/create_baidugt_pkl.py \
  --data-root /path/to/ground_truth_baidu \
  --fragments data/baiduGT/fragments_train.txt \
  --out-dir data/baiduGT \
  --split train \
  --ref-frame ego \
  --cam-list cam0 cam1 cam8 cam9 cam10 cam11 \
  --num-workers 16
```

输出：

```text
data/baiduGT/baidugt_train_infos.pkl
修改--split val 即可生成验证集
data/baiduGT/baidugt_val_infos.pkl
```

### 6.2 参数含义

| 参数 | 含义 |
|---|---|
| `--data-root` | 百度数据总根目录 |
| `--fragments` | fragment 名称列表 |
| `--out-dir` | PKL 输出目录 |
| `--split` | `train`、`val` 或 `test`，同时决定输出文件名 |
| `--cam-list` | 写入 PKL 的相机集合与顺序；必须与训练配置一致 |
| `--ref-frame` | `ego` 或 `lidar`；必须与 Dataset 配置一致 |
| `--num-workers` | fragment 级多进程数量；默认使用全部 CPU 核心，实际建议显式限制 |
| `--use-labeled-txt` | 改用 `labeled.txt/pre_extra` 生成 3D 标注；默认关闭 |


### 6.3 验证 PKL

```bash
python tools/test_pkl_loading.py \
  --pkl-file data/baiduGT/baidugt_train_infos.pkl
```
当前仓库自带文件的实际检查结果为：

```text
data/baiduGT/baidugt_train_infos.pkl: 19897 samples
data/baiduGT/baidugt_val_infos.pkl:    4179 samples
ref_frame: ego
cam_list: cam0 cam1 cam8 cam9 cam10 cam11
```

训练和验证文件均包含预期顶层 key，首样本包含 `annos`、2D 框、相机配置、`lidar_pose` 和 `lidar_velocity`。

### 6.6 修补旧 PKL 的错误 3D 标注

如果旧 PKL 使用了不准确的 `labeled.txt/pre_extra`，可只对指定 fragment 强制用 `3D_OD/lidar/*.json` 重建 `annos`：

```bash
python tools/patch_baidugt_pkl_force_json.py \
  --pkl data/baiduGT/baidugt_train_infos.pkl \
  --fragments 20250809_184816 20250810_140407 \
  --dry-run
```

确认统计结果后去掉 `--dry-run`。脚本默认原地更新并创建备份，也可以通过 `--out` 写到新文件。除非已有额外备份，不建议使用 `--no-backup`。

## 7. 从 PKL 生成 K-means Anchor（NPY）

百度 PKL 的结构不同于 nuScenes 的 `infos/gt_boxes`，因此优先使用百度专用脚本：

```bash
python projects/mmdet3d_plugin/datasets/baiduGT_pkl_anchor_mhr.py \
  --pkl-file data/baiduGT/baidugt_train_infos.pkl \
  --num-anchor 900 \
  --detection-range 80 \
  --sample-ratio 1.0 \
  --output data/baiduGT/baiduGT_kmeans900.npy
```

输出 anchor 的形状通常为：

```text
(900, 11)
```

11 维布局为：

```text
[x, y, z, log(l), log(w), log(h), sin(yaw), cos(yaw), vx, vy, vz]
```

脚本用 3D GT 中心进行 K-means，并以有效 GT 的平均尺寸初始化 `l/w/h`。如果有效框数量小于 `--num-anchor`，脚本会自动减少聚类中心数；此时必须同步修改配置中的 `num_anchor`，否则模型读取 anchor 时会形状不匹配。

生成后修改配置：

```python
model = dict(
    head=dict(
        instance_bank=dict(
            num_anchor=900,
            anchor="data/baiduGT/baiduGT_kmeans900.npy",
        )
    )
)
```

## 8. 训练前必须修改的配置项

以主配置为例，至少检查以下内容：

```text
projects/configs
推荐配置为：
L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py
```

### 8.1 数据与索引路径

```python
data_root = "/path/to/ground_truth_baidu"
train_ann_file = "data/baiduGT/baidugt_train_infos.pkl"
val_ann_file = "data/baiduGT/baidugt_val_infos.pkl"
```

注意：当前配置文本使用了 `baiduGT_infos_train.pkl/baiduGT_infos_val.pkl`，而转换脚本和仓库现有文件实际使用小写形式 `baidugt_train_infos.pkl/baidugt_val_infos.pkl`。运行前必须统一文件名。

### 8.2 Anchor 路径

```python
anchor="data/baiduGT/baiduGT_kmeans900.npy"
```

### 8.3 预训练、断点和工作目录

```python
model["img_backbone"]["pretrained"] = "ckpt/resnet50-19c8e357.pth"
load_from = None
resume_from = None
```

- `load_from`：只加载模型权重，适合新增或重新开启 2D/深度分支时使用。
- `resume_from`：恢复模型、优化器和 runner 状态，只适合网络参数组完全一致的续训。
- 当前主配置含有历史服务器的绝对 `resume_from`，在新环境中必须删除或改为真实 checkpoint。

### 8.4 GPU、batch 和 epoch 长度

查看样本数量

```bash
python tools/num_iters_pre_epoch_quantity.py \
  data/baiduGT/baidugt_train_infos.pkl \
  data/baiduGT/baidugt_val_infos.pkl
```

然后按实际训练集长度和总 batch size 更新：

```python
num_iters_per_epoch = len_train_set // total_batch_size
```

还应根据机器内存调整：

```python
data = dict(
    samples_per_gpu=...,
    workers_per_gpu=...,
    dataloader_cfg=dict(prefetch_factor=1, persistent_workers=True),
)
```

### 8.5 相机数量必须全链路一致

以下配置必须一致：

```python
cam_list_6v = ["cam0", "cam1", "cam8", "cam9", "cam10", "cam11"]
data_config["cams"]
data_config["Ncams"]
data.train/val/test["cam_list"]
model.head.deformable_model["num_cams"]
PKL metadata["cam_list"]
```

## 9. 主配置的数据 Pipeline

### 9.1 2D bbox 坐标注意事项

当前源码的 PKL 转换器会把 XML 中的 `[xmin, ymin, xmax, ymax]` 原样写入 PKL；`BaiduGT_Aux2dDataset` 的 PKL 快速路径也会直接读取这些坐标。随后 `PrepareImageInputs` 使用同一个图像单应矩阵同步变换图像和 2D 框。

因此必须确保 XML bbox 本来就在对应原始 `cam.jpg` 的像素坐标系中。部分旧 Markdown 写过“固定从 1920x1080 缩放到实际图像尺寸”，但当前源码没有这一步，不能依赖旧说明。

如果使用 `UndistortImage`，当前实现只对图像调用 `cv2.undistort`，不会精确变换 2D bbox；带 2D 辅助监督时应先确认去畸变后的框仍然对齐。

## 10. 在 Sparse4D V3 基础上新增的注册模块

### 10.1 Dataset 注册

| 注册名 | 文件 | 功能 |
|---|---|---|
| `BaiduGT_Dataset` | `datasets/baiduGT_dataset_aux2d.py` | 百度 3D 检测/跟踪 Dataset；支持 fragment TXT 或 PKL 两种加载路径、ego/lidar 坐标系、多相机标定、时序分组和速度语义处理。 |
| `BaiduGT_Aux2dDataset` | 同上 | 继承 `BaiduGT_Dataset`，额外返回逐相机 `gt_boxes_2d/gt_labels_2d`，供 2D 辅助头训练。 |
| `NuScenes3DDetTrackAux2dDataset` | `datasets/nuscenes_3d_det_track_dataset.py` | nuScenes 的 2D 辅助监督兼容 Dataset，主要用于辅助分支对照配置。 |

`BaiduGT_Dataset` 的关键改动不是简单改路径，而是统一构建：

- `pts_filename`、多相机 `img_filename`。
- `lidar2global` 或 `ego2global`。
- 每相机 `cam_intrinsic`、`cam_distortion`、`lidar2cam/ego2cam`、`lidar2img/ego2img`。
- 3D 框 `[x,y,z,l,w,h,yaw,vx,vy,vz]`、类别和 track id。
- fragment 级时序分组，防止不同片段错误共享时序状态。

### 10.2 百度专用 Pipeline 注册

| 注册名 | 功能 |
|---|---|
| `LoadMultiImageDiffSizeFromFiles` | 允许每个视图分辨率不同，逐相机加载图像并保留各自 shape。 |
| `LoadPcdPointsFromFile` | 读取 PCD、BIN、NPY 点云；PCD 强制使用 Open3D；支持 LiDAR -> ego 坐标转换。 |
| `ResizeCropImage` | 将不同分辨率图像统一到固定尺寸，更新 K/投影矩阵并同步变换 2D 框。 |
| `ResizeCropImage_crop` | 独立的旧可视化裁剪版本；不处理 2D bbox，只有显式配置时才生效。 |
| `UndistortImage` | 使用 K 和 D 对每相机图像去畸变。 |
| `PrepareImageInputs` | 当前主配置使用的多相机加载与几何增强模块；统一处理图像、K、投影矩阵和 2D 框。 |
| `LoadAnnotationsBEVDepth` | 为兼容配置保留的占位模块，当前只原样返回输入，不修改 3D 框。 |
| `BaiduGTSparse4DAdaptor` | 把百度字段适配为 Sparse4D 输入，生成畸变参数、焦距、时序位姿并完成张量化。 |

### 10.3 模型与主干注册

| 注册名 | Registry | 功能 |
|---|---|---|
| `Sparse4DAuxBbox2d` | `DETECTORS` | 在原 `Sparse4D` 上增加 2D 分支；训练时联合计算 3D、2D 和可选深度损失。推理输出仍以 3D Sparse4D 结果为主。 |
| `RMYOLOXHead` | `PLUGIN_LAYERS` | 共享 FPN 特征的逐相机 YOLOX 头，输出分类、框回归和 objectness，使用 SimOTA 分配。 |
| `DeformableFeatureAggregationDist` | `ATTENTION` | 在 3D keypoint 投影时显式使用 8 维 OpenCV 畸变系数，再对多相机、多尺度特征采样与加权融合。 |
| `ViTEVA02` | `BACKBONES` | 将 mmpretrain 的 EVA02 ViT 包装并注册到 mmdet backbone registry；依赖可用的 mmpretrain 实现。 |

`DeformableFeatureAggregationDist` 使用的畸变参数顺序为：

```text
[k1, k2, p1, p2, k3, k4, k5, k6]
```

投影过程先把 3D keypoint 变换到相机坐标，再应用有理径向畸变和切向畸变，最后用 `fx/fy/cx/cy` 转为像素坐标。相比原始 `DeformableFeatureAggregation` 只使用 `projection_mat` 的针孔投影，这一模块更适合百度广角/有明显畸变参数的相机。

### 10.4 Hook 注册

| 注册名 | 功能 |
|---|---|
| `Rotate3DScheduleHook` | 按 epoch 分阶段增大 Dataset 的 `rot3d_range`，主配置从约 3°、6°逐步增加到 10°，降低训练初期强旋转增强带来的不稳定。 |


## 11. 配置文件选择

| 配置 | 主要用途 |
|---|---|
| `L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py` | 当前 L20 主入口：6V、ego、PKL、2D+深度监督、畸变感知聚合。 |
| `L20_sparse4dv3_r50_1x8_352x704_auxbbox2d_depthON_baiduGT_6V_cam2ego_pkl_from_latest.py` | 从已有 latest/指定权重开启深度分支的变体；重点检查 `load_from`。 |
| `sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego.py` | 不依赖预生成 PKL、按 fragment 运行时扫描原始数据的 6V 版本。 |
| `sparse4dv3_temporal_r50_1x8_bs6_352x704_auxbbox2d_depth_baiduGT_6V_cam2ego_pkl.py` | 较早的 6V PKL 配置，包含本地绝对路径，适合参考而非直接运行。 |
| `sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT.py` | 百度 2D 辅助监督的较早 256x704 配置。 |
| `sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V.py` | 7 相机 2D 辅助监督变体。 |
| `sparse4dv3_temporal_eva02_1x8_bs6_640x1600_baiduGT_7V.py` | EVA02 大分辨率 7 相机变体。 |
| `sparse4dv3_temporal_r50_1x8_bs6_256x704_baiduGT.py` | 不使用 2D 辅助分支的百度基础配置。 |
| `sparse4dv3_temporal_r50_1x8_bs6_256x704.py` | 原始 nuScenes Sparse4D V3 参考配置。 |