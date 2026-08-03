#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
CHECKPOINT=$3
WORK_DIR=$4
PORT=${PORT:-28650}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
/root/miniforge3/envs/sam_adapter/bin/python3 -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --resume-from $CHECKPOINT --launcher pytorch --work-dir=$WORK_DIR
