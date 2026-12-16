#!/usr/bin/env bash
# ============================================================================
# 在目标机器上加载并启动 letools 双环境镜像
#   镜像内容: CUDA 12.8 + ROS Noetic + conda env letools(2.9.1) + lingbotvla2(2.8.0)
#   前置条件: NVIDIA 驱动 >= 570、nvidia-container-toolkit、docker
# 镜像包默认在当前仓库的 docker/ 目录下, 也可用 -t 指定任意路径
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_TAR_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="letools:lingbotvla2-slim-20261215"
TAR_NAME="letools-lingbotvla2-slim-20261215.tar.gz"
TAR="${DEFAULT_TAR_DIR}/${TAR_NAME}"
CONTAINER="letools"
WORKSPACE="${REPO_ROOT}"
HF_CACHE="${HOME}/.cache/huggingface"
DO_LOAD=1
DO_VERIFY=1
CHECK_ONLY=0
IMAGE_EXPLICIT=0
TAR_EXPLICIT=0

log()  { printf '\033[32m[INFO]\033[0m %s\n' "$*"; }
warn() { printf '\033[33m[WARN]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[FAIL]\033[0m %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
用法: start-letools.sh [选项]

  -w, --workspace DIR   要挂进容器的代码目录, 默认当前仓库根目录
  -t, --tar PATH        镜像包路径, 默认 <仓库>/docker/letools-lingbotvla2-slim-20261215.tar.gz
                        指定后默认从文件名推导镜像 tag, 如 letools-xxx.tar.gz -> letools:xxx
  -i, --image REF       显式指定镜像 tag, 默认 letools:lingbotvla2-slim-20261215
  -n, --name NAME       容器名, 默认 letools
      --no-load         跳过导入, 直接启动已存在的镜像
      --skip-verify     跳过 tar 包的 sha256 校验
      --check           只做环境自检, 不导入也不启动
  -h, --help            显示本帮助

示例:
  ./start-letools.sh
  ./start-letools.sh -w /data/code/LeTools-Learning
  ./start-letools.sh -t /data/images/letools-lingbotvla2-slim-20261215.tar.gz
EOF
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -w|--workspace) WORKSPACE="$2"; shift 2 ;;
    -t|--tar)       TAR="$2"; TAR_EXPLICIT=1; shift 2 ;;
    -i|--image)     IMAGE="$2"; IMAGE_EXPLICIT=1; shift 2 ;;
    -n|--name)      CONTAINER="$2"; shift 2 ;;
    --no-load)      DO_LOAD=0; shift ;;
    --skip-verify)  DO_VERIFY=0; shift ;;
    --check)        CHECK_ONLY=1; shift ;;
    -h|--help)      usage ;;
    *) die "未知参数: $1 (用 -h 查看帮助)" ;;
  esac
done

# -t 指定了镜像包但没显式给 -i 时, 从文件名推导 tag: letools-<tag>.tar.gz -> letools:<tag>
if [[ ${TAR_EXPLICIT} -eq 1 && ${IMAGE_EXPLICIT} -eq 0 ]]; then
  tar_base="${TAR##*/}"
  tar_base="${tar_base%.gz}"
  tar_base="${tar_base%.tar}"
  tar_base="${tar_base%.tgz}"
  tar_base="${tar_base%.zst}"
  [[ "${tar_base}" == letools-* ]] && IMAGE="letools:${tar_base#letools-}"
fi
SHA_FILE="${TAR}.sha256"

# ---------------------------------------------------------------- 1. 基础检查
log "检查 docker"
command -v docker >/dev/null 2>&1 || die "未找到 docker, 请先安装 docker engine"
docker info >/dev/null 2>&1 || die "docker 守护进程未运行, 请执行: sudo systemctl start docker"

log "检查 NVIDIA 驱动与容器 GPU 支持"
command -v nvidia-smi >/dev/null 2>&1 || die "宿主机未安装 NVIDIA 驱动"
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
log "GPU: ${GPU_NAME} / 驱动: ${DRIVER_VER}"

DRIVER_MAJOR="${DRIVER_VER%%.*}"
if [[ "${DRIVER_MAJOR}" -lt 570 ]]; then
  warn "驱动版本 ${DRIVER_VER} 低于 570, CUDA 12.8 可能无法正常工作"
fi

if ! command -v nvidia-container-runtime-hook >/dev/null 2>&1 \
   && ! command -v nvidia-container-toolkit >/dev/null 2>&1; then
  die "未检测到 nvidia-container-toolkit, 请安装后再试 (否则 --gpus 参数会失败)"
fi

# GPU 透传方式: docker 28+ 的 --gpus 走 CDI 解析, 若缺 amd.com/gpu spec 会报
# "AMD CDI spec not found"; 优先用显式 CDI 设备, 否则回退 --gpus all
GPU_ARGS=()
if command -v nvidia-ctk >/dev/null 2>&1 \
   && nvidia-ctk cdi list 2>/dev/null | grep -qx 'nvidia.com/gpu=all'; then
  GPU_ARGS=(--device nvidia.com/gpu=all)
  log "GPU 透传方式: CDI (nvidia.com/gpu=all)"
else
  GPU_ARGS=(--gpus all)
  log "GPU 透传方式: --gpus all"
fi

if [[ ${CHECK_ONLY} -eq 1 ]]; then
  log "自检通过, 未执行导入/启动"
  exit 0
fi

# ------------------------------------------------------------- 2. 导入镜像
log "目标镜像: ${IMAGE}"
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  [[ ${DO_LOAD} -eq 1 ]] || die "本机没有镜像 ${IMAGE}, 且指定了 --no-load"
  [[ -f "${TAR}" ]] || die "找不到镜像包: ${TAR} (用 -t 指定路径)"
  log "镜像包: ${TAR}"

  if [[ ${DO_VERIFY} -eq 1 && -f "${SHA_FILE}" ]]; then
    log "校验 ${TAR##*/} 的 sha256 (大文件需要几分钟)"
    ( cd "$(dirname "${TAR}")" && sha256sum -c "${SHA_FILE##*/}" ) || die "校验失败, 镜像包可能损坏, 请重新拷贝"
  fi

  log "导入镜像 ${IMAGE} (约 31G 解压, 需要几分钟)"
  if command -v pigz >/dev/null 2>&1; then
    load_out="$(pigz -dc "${TAR}" | docker load)"
  else
    warn "未安装 pigz, 回退到单线程 gzip, 速度较慢"
    load_out="$(gzip -dc "${TAR}" | docker load)"
  fi
  printf '%s\n' "${load_out}"

  loaded_ref="$(printf '%s\n' "${load_out}" | sed -n 's/^Loaded image: //p' | tail -1)"
  if [[ -n "${loaded_ref}" && "${loaded_ref}" != "${IMAGE}" ]]; then
    warn "镜像包内实际 tag 为 ${loaded_ref}, 与推导的 ${IMAGE} 不一致, 改用 ${loaded_ref}"
    IMAGE="${loaded_ref}"
  fi
  docker image inspect "${IMAGE}" >/dev/null 2>&1 || die "导入后仍找不到镜像 ${IMAGE}"
else
  log "镜像 ${IMAGE} 已存在, 跳过导入"
fi

# ------------------------------------------------------------- 3. 准备挂载目录
[[ -d "${WORKSPACE}" ]] || die "代码目录不存在: ${WORKSPACE}"
mkdir -p "${HF_CACHE}"
log "代码目录: ${WORKSPACE} -> /workspace/LeTools-Learning"
log "模型缓存: ${HF_CACHE} -> /root/.cache/huggingface"

# --------------------------------------------------------------- 4. 启动容器
if docker container inspect "${CONTAINER}" >/dev/null 2>&1; then
  existing_image="$(docker inspect -f '{{.Config.Image}}' "${CONTAINER}")"
  if [[ "${existing_image}" != "${IMAGE}" ]]; then
    die "容器 ${CONTAINER} 已存在, 但用的是 ${existing_image}, 不是 ${IMAGE}
       先删掉旧容器再重试: docker rm -f ${CONTAINER}  (或换 -n 起另一个容器)"
  fi
  log "容器 ${CONTAINER} 已存在, 直接进入"
  docker start -ai "${CONTAINER}"
  exit 0
fi

# 本机出现过 .pyc 缓存偶发损坏(疑似非正常掉电/无 ECC 内存), 禁用字节码缓存写入以规避导入失败
log "创建并进入容器 ${CONTAINER}"
exec docker run -it \
  --name "${CONTAINER}" \
  "${GPU_ARGS[@]}" \
  --network host \
  --ipc host \
  --security-opt label=disable \
  --restart no \
  -e HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "${WORKSPACE}:/workspace/LeTools-Learning" \
  -v "${HF_CACHE}:/root/.cache/huggingface" \
  -w /workspace/LeTools-Learning \
  "${IMAGE}" \
  bash
