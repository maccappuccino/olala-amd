#!/usr/bin/env bash

# Source this file before starting a ROCm application.
# AMD_GPU_INDEX may override the default physical GPU index.

unset ROCR_VISIBLE_DEVICES
unset CUDA_VISIBLE_DEVICES
unset GPU_DEVICE_ORDINAL

export HIP_VISIBLE_DEVICES="${AMD_GPU_INDEX:-0}"
