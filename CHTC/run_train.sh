#!/bin/bash
set -e  # Exit immediately if any command fails


RUN_NAME=$1
DATASETS=$2

DATASETS_LIST=$(echo "$DATASETS" | tr ',' ' ')

# Ensure checkpoints directory exists
mkdir -p checkpoints

python3 execute_train.py -d $DATASETS_LIST