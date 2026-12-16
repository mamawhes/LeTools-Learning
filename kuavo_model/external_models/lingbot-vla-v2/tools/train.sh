#!/bin/bash
# kuavo_left_5w 训练启动脚本（在 detached screen 中运行，关闭终端后训练继续）
# 用法: bash tools/train.sh

SCREEN_NAME=${SCREEN_NAME:-lingbot_train}
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_FILE="$REPO_DIR/log.txt"

# 若已有同名 screen 会话，先杀掉，避免残留进程占用 62500 端口
if screen -ls | grep -qE "[.]${SCREEN_NAME}[[:space:]]"; then
  echo "杀掉已存在的 screen 会话: $SCREEN_NAME"
  screen -S "$SCREEN_NAME" -X quit
  sleep 2
fi

# screen 内执行完整训练命令（环境变量 + torchrun + tee 日志）
screen -dmS "$SCREEN_NAME" bash -lc "
  export PATH=/root/miniconda3/bin:\$PATH
  export PYTHONUNBUFFERED=1
  export OMP_NUM_THREADS=8
  export MKL_NUM_THREADS=8
  export CUDA_VISIBLE_DEVICES=0
  export TOKENIZERS_PARALLELISM=false
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export DISABLE_TELEMETRY=1

  NNODES=\${NNODES:=1}
  NPROC_PER_NODE=\${NPROC_PER_NODE:=1}
  NODE_RANK=\${NODE_RANK:=0}
  MASTER_ADDR=\${MASTER_ADDR:=0.0.0.0}
  MASTER_PORT=\${MASTER_PORT:=62500}

  cd $REPO_DIR || exit 1
  rm -f $LOG_FILE
  echo \"[screen-launcher] start \$(date)\"

  torchrun --nnodes=\$NNODES --nproc-per-node \$NPROC_PER_NODE --node-rank \$NODE_RANK \
    --master-addr=\$MASTER_ADDR --master-port=\$MASTER_PORT \
    tasks/vla/train_lingbotvla.py ./configs/vla/kuavo/kuavo_left_5w.yaml 2>&1 | tee $LOG_FILE

  echo \"[screen-launcher] train exited \$? at \$(date)\"
  exec bash
"

echo "已在 screen 会话 [$SCREEN_NAME] 中启动训练"
echo "查看日志: tail -f $LOG_FILE"
echo "进入会话: screen -r $SCREEN_NAME"
