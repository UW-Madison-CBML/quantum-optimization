#!/bin/bash
set -e  # Exit immediately if any command fails

# Ensure checkpoints directory exists
mkdir -p checkpoints

python3 execute_train.py