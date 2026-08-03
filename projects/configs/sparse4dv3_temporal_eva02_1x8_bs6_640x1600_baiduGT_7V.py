# ================ base config ===================
plugin = True
plugin_dir = "projects/mmdet3d_plugin/"
dist_params = dict(backend="nccl")
log_level = "INFO"
work_dir = None

# 4 GPUs * 1 sample/gpu（EVA-L 内存占用大，维持实际可跑的 batch）
total_batch_size = 52
num_gpus = 4
batch_size = total_batch_size // num_gpus  # =1 / GPU
num_iters_per_epoch = int(155581 // (num_gpus * batch_size))  # BaiduGT-7V训练序列长度
num_epochs = 50
checkpoint_epoch_interval = 1

checkpoint_config = dict(
    interval=num_iters_per_epoch * checkpoint_epoch_interval
)
log_config = dict(
    interval=51,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(type="TensorboardLoggerHook"),
    ],
)
load_from = None
resume_from = None

workflow = [("train", 1)]
# 开启混合精度以节省显存，使用动态 loss scale 避免溢出导致的 NaN
#fp16 = dict(loss_scale="dynamic")

# (width, height)
input_shape = (960, 384)

tracking_test = True
tracking_threshold = 0.2

# ================== model ========================
class_names = [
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

num_classes = len(class_names)
embed_dims = 256
num_groups = 8
num_decoder = 4
num_single_frame_decoder = 1
use_deformable_func = True
strides = [8, 16, 32]
num_levels = len(strides)
num_depth_layers = 3
drop_out = 0.1
temporal = True
decouple_attn = True
with_quality_estimation = True

cam_list_7v = [
    "cam0",
    "cam1",
    "cam3",
    "cam8",
    "cam9",
    "cam10",
    "cam11",
]

model = dict(
    type="Sparse4D",
    use_grid_mask=True,
    use_deformable_func=use_deformable_func,
    img_backbone=dict(
        type="ViTEVA02",
        arch="large",
        img_size=input_shape[::-1],  # (h, w)
        patch_size=16,
        out_type="featmap",
        # 仅取 3 个尺度以匹配 FPN num_outs=3
        out_indices=(11, 17, 23),
        with_cls_token=True,
        use_checkpoint=True,
        final_norm=False,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        proj_drop_rate=0.0,
        # 训练初期先设为 0，交给 DropScheduleHook 渐进上调
        drop_path_rate=0.0,
        init_cfg=dict(
            type="Pretrained",
            checkpoint="/wangbin/sparse4d_eva/ckpt/eva02_L_coco_det_sys_o365.pth",
        ),
    ),
    img_neck=dict(
        type="FPN",
        num_outs=num_levels,
        start_level=0,
        out_channels=embed_dims,
        add_extra_convs="on_output",
        relu_before_extra_convs=True,
        in_channels=[1024, 1024, 1024],
    ),
    head=dict(
        type="Sparse4DHead",
        cls_threshold_to_reg=0.05,
        decouple_attn=decouple_attn,
        instance_bank=dict(
            type="InstanceBank",
            num_anchor=900,
            embed_dims=embed_dims,
            anchor="/wangbin/sparse4d_eva/data/baiduGT/baiduGT_kmeans900.npy",
            anchor_handler=dict(type="SparseBox3DKeyPointsGenerator"),
            num_temp_instances=600 if temporal else -1,
            confidence_decay=0.6,
            feat_grad=False,
        ),
        anchor_encoder=dict(
            type="SparseBox3DEncoder",
            vel_dims=3,
            embed_dims=[128, 32, 32, 64] if decouple_attn else 256,
            mode="cat" if decouple_attn else "add",
            output_fc=not decouple_attn,
            in_loops=1,
            out_loops=4 if decouple_attn else 2,
        ),
        num_single_frame_decoder=num_single_frame_decoder,
        operation_order=(
            [
                "gnn",
                "norm",
                "deformable",
                "ffn",
                "norm",
                "refine",
            ]
            * num_single_frame_decoder
            + [
                "temp_gnn",
                "gnn",
                "norm",
                "deformable",
                "ffn",
                "norm",
                "refine",
            ]
            * (num_decoder - num_single_frame_decoder)
        )[2:],
        temp_graph_model=dict(
            type="MultiheadAttention",
            embed_dims=embed_dims if not decouple_attn else embed_dims * 2,
            num_heads=num_groups,
            batch_first=True,
            dropout=drop_out,
        )
        if temporal
        else None,
        graph_model=dict(
            type="MultiheadAttention",
            embed_dims=embed_dims if not decouple_attn else embed_dims * 2,
            num_heads=num_groups,
            batch_first=True,
            dropout=drop_out,
        ),
        norm_layer=dict(type="LN", normalized_shape=embed_dims),
        ffn=dict(
            type="AsymmetricFFN",
            in_channels=embed_dims * 2,
            pre_norm=dict(type="LN"),
            embed_dims=embed_dims,
            feedforward_channels=embed_dims * 4,
            num_fcs=2,
            ffn_drop=drop_out,
            act_cfg=dict(type="ReLU", inplace=True),
        ),
        deformable_model=dict(
        type="DeformableFeatureAggregationDist",
        embed_dims=embed_dims,
        num_groups=num_groups,
        num_levels=num_levels,
        num_cams=7,
        # 训练初期先设为 0，交给 DropScheduleHook 渐进上调
        attn_drop=0.0,
        use_deformable_func=use_deformable_func,
        use_camera_embed=True,
        residual_mode="cat",
        kps_generator=dict(
            type="SparseBox3DKeyPointsGenerator",
                num_learnable_pts=6,
                fix_scale=[
                    [0, 0, 0],
                    [0.45, 0, 0],
                    [-0.45, 0, 0],
                    [0, 0.45, 0],
                    [0, -0.45, 0],
                    [0, 0, 0.45],
                    [0, 0, -0.45],
                ],
            ),
        ),
        refine_layer=dict(
            type="SparseBox3DRefinementModule",
            embed_dims=embed_dims,
            num_cls=num_classes,
            refine_yaw=True,
            with_quality_estimation=with_quality_estimation,
        ),
        sampler=dict(
            type="SparseBox3DTarget",
            num_dn_groups=5,
            num_temp_dn_groups=3,
            dn_noise_scale=[2.0] * 3 + [0.5] * 8,
            max_dn_gt=32,
            add_neg_dn=True,
            cls_weight=2.0,
            box_weight=0.25,
            reg_weights=[2.0] * 3 + [0.5] * 3 + [0.0] * 5,
            cls_wise_reg_weights={
                class_names.index("traffic_cone"): [
                    2.0,
                    2.0,
                    2.0,
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                ],
            },
        ),
        loss_cls=dict(
            type="FocalLoss",
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0,
        ),
        loss_reg=dict(
            type="SparseBox3DLoss",
            loss_box=dict(type="L1Loss", loss_weight=0.25),
            loss_centerness=dict(type="CrossEntropyLoss", use_sigmoid=True),
            loss_yawness=dict(type="GaussianFocalLoss"),
            cls_allow_reverse=[],
        ),
        decoder=dict(type="SparseBox3DDecoder"),
        reg_weights=[2.0] * 3 + [1.0] * 8,
    ),
)

# ================== data ========================
dataset_type = "BaiduGT_Dataset"
data_root = "/defaultShare/default_group/human_factor_data/ground_truth_baidu"
fragments_file = "data/baiduGT/fragments.txt"
fragments_val_file = "data/baiduGT/fragments_val.txt"
file_client_args = dict(backend="disk")

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True
)

# BEVDet 风格的图像增强配置（高度, 宽度）
data_config = dict(
    cams=["cam0", "cam1", "cam3", "cam8", "cam9", "cam10", "cam11"],
    Ncams=7,  # 初始 7 路，训练中由 CamProbScheduleHook 按概率下调
    input_size=(384, 960),
    src_size=(900, 1600),
    resize=(-0.06, 0.11),
    rot=(-5.4, 5.4),
    flip=True,
    crop_h=(0.0, 0.0),
    resize_test=0.0,
)

train_pipeline = [
    dict(type="PrepareImageInputs", is_train=True, sequential=True, data_config=data_config),
    dict(type="PhotoMetricDistortionMultiViewImage"),  # 不想颜色抖动可删掉本行
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(
        type="CircleObjectRangeFilter",
        class_dist_thred=[55] * len(class_names),
    ),
    dict(type="BaiduGTSparse4DAdaptor"),
    dict(
        type="Collect",
        keys=[
            "img",
            "timestamp",
            "projection_mat",
            "image_wh",
            "focal",
            "gt_bboxes_3d",
            "gt_labels_3d",
            "cam_intrinsic",
            "cam_distortion",
            "lidar2cam",
        ],
        meta_keys=[
            "T_global",
            "T_global_inv",
            "timestamp",
            "instance_id",
            "fragment_name",
        ],
    ),
]

test_pipeline = [
    dict(type="PrepareImageInputs", is_train=False, sequential=True, data_config=data_config),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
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
        meta_keys=["T_global", "T_global_inv", "timestamp", "fragment_name"],
    ),
]

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False,
)

data_basic_config = dict(
    type=dataset_type,
    data_base_path=data_root,
    classes=class_names,
    modality=input_modality,
    version="v1.0-trainval",
)

data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=20,
    train=dict(
        **data_basic_config,
        cam_list=cam_list_7v,
        fragments=fragments_file,
        pipeline=train_pipeline,
        test_mode=False,
        with_seq_flag=True,
        sequences_split_num=16,
    ),
    val=dict(
        **data_basic_config,
        cam_list=cam_list_7v,
        fragments=fragments_val_file,
        pipeline=test_pipeline,
        test_mode=True,
        tracking=tracking_test,
        tracking_threshold=tracking_threshold,
    ),
    test=dict(
        **data_basic_config,
        cam_list=cam_list_7v,
        fragments=fragments_val_file,
        pipeline=test_pipeline,
        test_mode=True,
        tracking=tracking_test,
        tracking_threshold=tracking_threshold,
    ),
)

# ================== training ========================
optimizer = dict(
    type="AdamW",
    # 降一半学习率以缓和梯度峰值
    lr=3e-4 * total_batch_size / 48 * 0.05,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={
            "img_backbone": dict(lr_mult=0.1),
        }
    ),
)
optimizer_config = dict(grad_clip=dict(max_norm=0.5, norm_type=2))
lr_config = dict(
    policy="CosineAnnealing",
    warmup="linear",
    warmup_iters=3000,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
)
runner = dict(
    type="IterBasedRunner",
    max_iters=num_iters_per_epoch * num_epochs,
)

# ================== eval ========================
vis_pipeline = [
    dict(type="LoadMultiImageDiffSizeFromFiles", to_float32=True),
    dict(
        type="Collect",
        keys=["img"],
        meta_keys=["timestamp", "lidar2img"],
    ),
]
evaluation = dict(
    interval=num_iters_per_epoch * 100,
    pipeline=vis_pipeline,
)

# 关闭随机掉相机；新增渐进式 drop/attn 调度 + NaN/Inf 熔断
custom_hooks = [
    dict(
        type="DropScheduleHook",
        iters_per_epoch=num_iters_per_epoch,
        start_epoch=10,            # 0-10 epoch 保持低值，10~20 线性抬升
        ramp_epochs=10,
        drop_path_start=0.0,
        drop_path_end=0.4,
        attn_drop_start=0.0,
        attn_drop_end=0.15,
        update_interval=10,
    ),
    # 第 20 个 epoch 后（含）恢复更强的 DN 噪声前三个尺度为 2.0
    dict(
        type="DnNoiseScheduleHook",
        iters_per_epoch=num_iters_per_epoch,
        trigger_epoch=20,
        dn_noise_scale=[2.0] * 3 + [0.5] * 8,
    ),
    dict(type="LossNanInfHook"),
]
