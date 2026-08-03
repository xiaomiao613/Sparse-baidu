"""
配置文件: 只训练2D检测分支

基于: projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT.py

修改点:
1. 使用自定义模型 Sparse4DOnlyBbox2d (只计算2D loss)
2. 加载预训练权重: work_dirs/.../latest.pth
3. 冻结 backbone + neck + head (3D分支)
4. 只训练 bbox2d_branch (2D分支)
5. 从头训练2D分支（重置权重）
"""

_base_ = [
    'projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT.py'
]

# ================== 修改1: 使用自定义模型 ==================
# 导入自定义模块（确保在所有子进程中都能注册）
custom_imports = dict(
    imports=[
        'sparse4d_bbox2d_only',  # 自定义模型
        'freeze_and_reset_hook',  # 自定义Hook
    ],
    allow_failed_imports=False
)

# 修改模型类型
model = dict(
    type='Sparse4DOnlyBbox2d',  # 使用自定义模型
    freeze_3d_branch=True,       # 冻结3D分支
    reset_bbox2d_weights=True,   # 重置2D分支权重
)

# ================== 修改2: 加载预训练权重 ==================
load_from = '/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT/latest.pth'
resume_from = None  # 不使用resume，而是用load_from

# ================== 修改3: 训练参数调整 ==================
# 因为只训练2D分支，可以增大batch size或调整训练轮数
total_batch_size = 16  # 保持不变
num_gpus = 4
batch_size = total_batch_size // num_gpus
num_iters_per_epoch = int(44027 // (num_gpus * batch_size))
num_epochs = 50  # 从100减少到50，因为只训练2D分支收敛更快

# ================== 修改4: 优化器配置 ==================
# 只优化2D分支，可以使用更大的学习率
optimizer = dict(
    type="AdamW",
    lr=1e-3,  # 2D分支使用较大学习率
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys={
            # 这些模块会被冻结，但还是设置lr_mult=0以防万一
            "img_backbone": dict(lr_mult=0.0),
            "img_neck": dict(lr_mult=0.0),
            "head": dict(lr_mult=0.0),
            # 2D分支使用正常学习率
            "bbox2d_branch": dict(lr_mult=1.0),
        }
    ),
)

optimizer_config = dict(grad_clip=dict(max_norm=25, norm_type=2))

lr_config = dict(
    policy="CosineAnnealing",
    warmup="linear",
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
)

runner = dict(
    type="IterBasedRunner",
    max_iters=num_iters_per_epoch * num_epochs,
)

# ================== 修改5: 添加自定义Hook ==================
custom_hooks = [
    dict(
        type='FreezeAndResetHook',
        freeze_modules=['img_backbone', 'img_neck', 'head'],  # 冻结这些模块
        reset_modules=['bbox2d_branch'],  # 重置2D分支权重
    )
]

# ================== 修改6: checkpoint和log配置 ==================
checkpoint_epoch_interval = 5
checkpoint_config = dict(
    interval=num_iters_per_epoch * checkpoint_epoch_interval
)

work_dir = '/xiaotong/Sparse4D_2D/version2/work_dirs/sparse4d_finetune_bbox2d_only'

log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(type="TensorboardLoggerHook"),
    ],
)

# ================== 修改7: 评估配置 ==================
# 评估间隔可以更频繁，因为训练更快
vis_pipeline = [
    dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
    dict(
        type="Collect",
        keys=["img"],
        meta_keys=["timestamp", "lidar2img"],
    ),
]
evaluation = dict(
    interval=num_iters_per_epoch * 5,  # 每5个epoch评估一次
    pipeline=vis_pipeline,
)
