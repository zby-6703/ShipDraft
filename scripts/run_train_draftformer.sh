#!/usr/bin/env bash
set -euo pipefail

# 从任意工作目录执行时，先切换到仓库根目录。
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

echo "===== 开始训练 DraftFormer 主配置 ====="
conda run -n draftformer --no-capture-output python -m DraftFormer.train_net \
  --config-file ./configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml

echo "===== 开始训练 DraftFormer DeformableEncoder 配置 ====="
conda run -n draftformer --no-capture-output python -m DraftFormer.train_net \
  --config-file ./configs/DraftFormer_DeformableEncoder.yaml

echo "===== 开始训练 DraftFormer Dual-DeformableDecoder 配置 ====="
conda run -n draftformer --no-capture-output python -m DraftFormer.train_net \
  --config-file ./configs/DraftFormer_Dual-DeformableDeocder.yaml

echo "===== 所有训练完成 ====="
