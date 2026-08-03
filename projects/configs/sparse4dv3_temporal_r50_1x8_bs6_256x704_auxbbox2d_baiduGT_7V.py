

# ================ base config ===================
plugin = True
plugin_dir = "projects/mmdet3d_plugin/"
dist_params = dict(backend="nccl")
log_level = "INFO"
work_dir = None

total_batch_size = 16
num_gpus = 4
batch_size = total_batch_size // num_gpus
num_iters_per_epoch = int(87604 // (num_gpus * batch_size))  # 根据BaiduGT数据集大小调整
#num_iters_per_epoch = int(155581 // (num_gpus * batch_size))  # 根据BaiduGT数据集大小调整,一百三十万数据
#num_iters_per_epoch = int(34149 // (num_gpus * batch_size))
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
resume_from = "/defaultShare/default_group/human_factor_data/ground_truth_baidu/ai/sparse4dv3_temporal_r50_1x8_bs6_256x704_auxbbox2d_baiduGT_7V/latest.pth"

workflow = [("train", 1)]
# fp16 = dict(loss_scale=32.0)
fp16 = None

input_shape = (704, 256)

tracking_test = True
tracking_threshold = 0.2

# ================== model ========================
# BaiduGT类别定义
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
num_decoder = 6
num_single_frame_decoder = 1
use_deformable_func = True  # mmdet3d_plugin/ops/setup.py needs to be executed
strides = [4, 8, 16, 32]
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
    type="Sparse4DAuxBbox2d",  # 使用支持2D监督的模型
    use_grid_mask=True,
    use_deformable_func=use_deformable_func,
    img_backbone=dict(
        type="ResNet",
        depth=50,
        num_stages=4,
        frozen_stages=-1,
        norm_eval=False,
        style="pytorch",
        with_cp=True,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type="BN", requires_grad=True),
        pretrained="ckpt/resnet50-19c8e357.pth",
    ),
    img_neck=dict(
        type="FPN",
        num_outs=num_levels,
        start_level=0,
        out_channels=embed_dims,
        add_extra_convs="on_output",
        relu_before_extra_convs=True,
        in_channels=[256, 512, 1024, 2048],
    ),
    depth_branch=dict(  # for auxiliary depth supervision
        type="DenseDepthNet",
        embed_dims=embed_dims,
        num_depth_layers=num_depth_layers,
        loss_weight=0.1,
    ),
    bbox2d_branch=dict(  # for auxiliary supervision only - 2D检测分支
        type="RMYOLOXHead",
        num_classes=num_classes,
        in_channels=256,
        stacked_convs=4,
        feat_channels=64,
        shared_norm=False,
        strides=[4, 8, 16, 32],
        in_indices=(0, 1, 2, 3),
        loss_cls=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            reduction='sum',
            loss_weight=1.0*0.1),
        loss_bbox=dict(
            type='IoULoss',
            mode='square',
            eps=1e-16,
            reduction='sum',
            loss_weight=5.0*0.1),
        loss_obj=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            reduction='sum',
            loss_weight=1.0*0.1),
        loss_l1=dict(type='L1Loss', reduction='sum', loss_weight=1.0*0.1),
        train_cfg=dict(assigner=dict(type='SimOTAAssigner', center_radius=2.5)),
        test_cfg=dict(
                nms_pre=1000,
                min_bbox_size=0,
                score_thr=0.2,
                nms=dict(type='nms', iou_threshold=0.5),
                max_per_img=100),
    ),
    head=dict(
        type="Sparse4DHead",
        cls_threshold_to_reg=0.05,
        decouple_attn=decouple_attn,
        instance_bank=dict(
            type="InstanceBank",
            num_anchor=900,
            embed_dims=embed_dims,
            anchor="/xiaotong/Sparse4D_2D/version2/data/baiduGT/baiduGT_kmeans900.npy",  # 您可能需要为BaiduGT生成新的anchor文件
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
            num_cams=7,  # BaiduGT使用7个相机
            attn_drop=0.15,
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
            cls_allow_reverse=[],  # BaiduGT没有barrier类别
        ),
        decoder=dict(type="SparseBox3DDecoder"),
        reg_weights=[2.0] * 3 + [1.0] * 8,
    ),
)

# ================== data ========================
dataset_type = "BaiduGT_Aux2dDataset"  # 使用支持2D监督的BaiduGT数据集
data_root = "/defaultShare/default_group/human_factor_data/ground_truth_baidu"  # 保持原始路径，数据集类会处理
fragments_file = "data/baiduGT/fragments.txt"
fragments_val_file = "data/baiduGT/fragments_val.txt"
file_client_args = dict(backend="disk")

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True
)

# BEVDet 风格的图像几何增强配置（H, W）
data_config = dict(
    cams=["cam0", "cam1", "cam3", "cam8", "cam9", "cam10", "cam11"],
    Ncams=7,
    input_size=(256, 704),
    src_size=(900, 1600),
    resize=(-0.06, 0.11),
    rot=(-5.4, 5.4),
    flip=True,
    crop_h=(0.0, 0.0),
    resize_test=0.0,
)

train_pipeline = [
    dict(
        type="LoadPcdPointsFromFile",
        coord_type="LIDAR",
        load_dim=6,
        use_dim=5,
        file_client_args=file_client_args,
    ),
    dict(type="PrepareImageInputs", is_train=True, sequential=True, data_config=data_config),
    dict(
        type="MultiScaleDepthMapGenerator",
        downsample=strides[:num_depth_layers],
    ),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type="BBoxRotation"),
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
            "gt_depth",
            "focal",
            "gt_bboxes_3d",
            "gt_labels_3d",
            "gt_boxes_2d",
            "gt_labels_2d",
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
            "gt_bboxes_3d",
            "gt_labels_3d",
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

data_aug_conf = {
    "resize_lim": (1.0, 1.0),           # 只用来提供 rot3d_range，不做2D缩放
    "final_dim": input_shape[::-1],     # (H, W) = (256, 704)
    "bot_pct_lim": (0.0, 0.0),
    "rot_lim": (0.0, 0.0),
    "H": 900,
    "W": 1600,
    "rand_flip": False,
    "rot3d_range": (-0.1, 0.1),         # 约 ±5.7°，先用小角度验证稳定性
}

data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=16,
    train=dict(
        **data_basic_config,
        cam_list=cam_list_7v,
        fragments=fragments_file,
        pipeline=train_pipeline,
        data_aug_conf=data_aug_conf,
        test_mode=False,
        with_seq_flag=True,
        sequences_split_num=16,  # 参考BaiduGT项目的配置
    ),
    val=dict(
        **data_basic_config,
        cam_list=cam_list_7v,
        fragments=fragments_val_file,
        pipeline=test_pipeline,
        data_aug_conf=data_aug_conf,
        test_mode=True,
        tracking=tracking_test,
        tracking_threshold=tracking_threshold,
    ),
    test=dict(
        **data_basic_config,
        cam_list=cam_list_7v,
        fragments=fragments_val_file,
        pipeline=test_pipeline,
        data_aug_conf=data_aug_conf,
        test_mode=True,
        tracking=tracking_test,
        tracking_threshold=tracking_threshold,
    ),
)

# ================== training ========================
optimizer = dict(
    type="AdamW",
    lr=3e-4*total_batch_size/48,
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys={
            "img_backbone": dict(lr_mult=0.5),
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
    # out_dir="./vis",  # for visualization
)

# ================== custom hooks ========================
custom_hooks = [
    dict(
        type="Rotate3DScheduleHook",
        iters_per_epoch=num_iters_per_epoch,
        max_epoch_1=3,
        max_epoch_2=6,
        max_epoch_3=10,
        max_deg_1=3.0,
        max_deg_2=6.0,
        max_deg_3=10.0,
        update_interval=10,
    ),
]
