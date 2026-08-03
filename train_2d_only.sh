#!/bin/bash

# 训练脚本: 只训练2D检测分支
# 使用方法: bash train_2d_only.sh

set -e  # 遇到错误立即退出

# 激活conda环境
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sam_adapter

# 设置GPU
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

echo "============================================================"
echo "训练配置:"
echo "  - 使用GPU: ${CUDA_VISIBLE_DEVICES}"
echo "  - GPU数量: ${NUM_GPUS}"
echo "  - 配置文件: sparse4d_finetune_bbox2d_only.py"
echo "============================================================"

# 注册自定义模块
python -c "from sparse4d_bbox2d_only import Sparse4DOnlyBbox2d; from freeze_and_reset_hook import FreezeAndResetHook; print('✓ 模块注册成功')"

echo ""
echo "开始训练..."
echo ""

# 设置Python路径（确保能找到projects模块）
export PYTHONPATH="${PWD}:${PYTHONPATH}"

# 启动训练
if [ $NUM_GPUS -gt 1 ]; then
    # 多卡训练
    python -m torch.distributed.launch \
        --nproc_per_node=$NUM_GPUS \
        --master_port=29500 \
        tools/train.py \
        sparse4d_finetune_bbox2d_only.py \
        --launcher pytorch
else
    # 单卡训练
    python tools/train.py \
        sparse4d_finetune_bbox2d_only.py \
        --launcher none \
        --gpus 1
fi

echo ""
echo "============================================================"
echo "训练启动完成！"
echo "日志目录: work_dirs/sparse4d_finetune_bbox2d_only/"
echo "============================================================"
