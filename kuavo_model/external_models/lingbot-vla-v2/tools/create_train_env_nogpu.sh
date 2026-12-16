#!/usr/bin/env bash
set -euo pipefail

# Adapted from create_train_env.sh for GPU-less ("无卡") rental servers.
# Differences from create_train_env.sh:
#   - Installs directly into the CURRENT default python (no conda env creation).
#   - CUDA availability is NOT asserted (only warned about), so it works
#     without a GPU. Re-run create_train_env.sh checks after switching to
#     GPU mode to verify the stack.
#   - flash-attn uses a prebuilt wheel by default (downloaded from GitHub
#     releases) to avoid the very slow source build on weak no-GPU CPUs.
#     Override with --flash-attn-wheel or FLASH_ATTN_WHEEL.

export PYTHONNOUSERSITE=1
export PIP_NO_INPUT=1
# Default to the (usually faster) aliyun mirror. Some packages are missing
# there (transformers/torchaudio/torchdata/torchcodec were pruned), so
# pip_install() retries with the TUNA mirror on failure. Override by
# exporting PIP_INDEX_URL before running.
export PIP_INDEX_URL="${PIP_INDEX_URL:-http://mirrors.aliyun.com/pypi/simple}"
PIP_FALLBACK_INDEX="${PIP_FALLBACK_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
# Also expose TUNA as an extra index so that build isolation (PEP 517)
# sub-processes -- which download their own setuptools/wheel and can't use
# our pip_install() retry wrapper -- find packages missing from aliyun on
# the first try instead of failing and retrying. All our requirements are
# version-pinned (==), so no version drift across indexes.
export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

# Install with the default index; on failure retry once with the fallback
# mirror (covers packages missing from aliyun).
pip_install() {
  "${PYTHON_BIN}" -m pip install "$@" || {
    echo "[INFO] Default index failed, retrying with fallback mirror: $*" >&2
    "${PYTHON_BIN}" -m pip install -i "${PIP_FALLBACK_INDEX}" "$@"
  }
}

PYTHON_BIN="${PYTHON_BIN:-python3}"
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-}"
# GitHub release/archive downloads redirect to CDN hosts that are often
# unreachable from CN servers. Downloads therefore go through proxy
# accelerators, tried in order (gh-proxy.com measured ~500KB/s from a CN
# rental box). An empty entry means direct GitHub (last resort).
GH_PROXIES=("https://gh-proxy.com" "https://ghfast.top" "")

# pip ignores installed dists for "name @ git+https://..." requirements and
# always clones, so rewrite git's GitHub URLs through the working proxy via
# env-based git config (no changes to the user's gitconfig).
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.https://gh-proxy.com/https://github.com/.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/"

# Download a github.com URL to DEST using the proxy list.
download_github_url() {
  local url="$1" dest="$2" proxy
  for proxy in "${GH_PROXIES[@]}"; do
    echo "Trying: ${proxy:+${proxy}/}${url}"
    if curl -fL --retry 2 --connect-timeout 10 --max-time 1800 \
         -o "${dest}" "${proxy:+${proxy}/}${url}"; then
      return 0
    fi
    rm -f "${dest}"
  done
  return 1
}

# Exact asset name from flash-attention v2.8.3 release (torch2.8 uses the
# cxx11 ABI TRUE build).
FLASH_ATTN_ASSET="flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
FLASH_ATTN_GITHUB_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${FLASH_ATTN_ASSET}"
LEROBOT_URL="https://github.com/huggingface/lerobot/archive/refs/tags/v0.4.2.tar.gz"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

usage() {
  cat <<'USAGE'
Usage: bash tools/create_train_env_nogpu.sh [--flash-attn-wheel PATH] [--python BIN]

Installs the lingbotvla2 training stack into the CURRENT default python
(no dedicated conda env). Intended for GPU-less ("无卡") rental servers:
package installation works fine without a GPU, only the CUDA runtime
checks are skipped.

Options:
  --python BIN          Python interpreter to use (default: python3).
                        Must be Python 3.12.
  --flash-attn-wheel P  Install flash-attn from this prebuilt wheel instead
                        of downloading. Same as FLASH_ATTN_WHEEL env var.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --flash-attn-wheel)
      FLASH_ATTN_WHEEL="${2:?--flash-attn-wheel requires a value}"
      shift 2
      ;;
    --python)
      PYTHON_BIN="${2:?--python requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

"${PYTHON_BIN}" - <<PY
import sys

version = "{}.{}".format(*sys.version_info[:2])
if version != "3.12":
    sys.exit(f"python 3.12 required, got {version}: {sys.executable}")
print("using", sys.executable, sys.version.split()[0])
PY

# No-GPU rental instances commonly cap memory via cgroup; importing torch
# can get OOM-killed with tight limits. Warn early so OOM kills later in the
# script are not surprising.
mem_max="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)"
if [[ "${mem_max}" != "max" && "${mem_max}" -lt 4294967296 ]]; then
  echo "[WARN] cgroup memory limit is $((mem_max / 1024 / 1024)) MiB. 'import torch' may be OOM-killed during the checks below; this does not mean the install failed." >&2
fi

# Unlike create_train_env.sh, CUDA availability is only a warning here.
# No-GPU rental instances often have a small cgroup memory limit (e.g. 2GB)
# and `import torch` can get OOM-killed (exit 137). The check therefore
# retries a few times and only WARNS on final failure -- a hard failure here
# does not mean the install is broken.
assert_torch_stack() {
  local attempt
  for attempt in 1 2 3; do
    if "${PYTHON_BIN}" - <<'PY'
import torch

expected = "2.8.0"
actual = torch.__version__.split("+", 1)[0]
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert actual == expected, f"torch version changed: expected {expected}, got {torch.__version__}"
if not torch.cuda.is_available():
    print("[WARN] CUDA is not available (expected in no-GPU mode). "
          "Re-check after switching to GPU mode.", flush=True)
PY
    then
      return 0
    fi
    echo "[WARN] torch check failed (attempt ${attempt}/3, often an OOM kill on low-memory no-GPU instances), retrying ..." >&2
    sleep 2
  done
  echo "[WARN] Could not verify torch (repeated OOM kills?). Install steps keep going; verify manually after switching to GPU mode:" >&2
  echo "[WARN]   python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'" >&2
}

pip_install -U pip setuptools wheel

# torch/torchvision are usually preinstalled on the rental image (+cu128).
# NOTE: some mirrors no longer carry torchaudio/torchdata/torchcodec
# (discontinued by PyTorch); TUNA still does.
pip_install \
  torch==2.8.0 torchvision==0.23.0
assert_torch_stack

pip_install \
  torchaudio==2.8.0 torchdata==0.11.0 torchcodec==0.6.0
assert_torch_stack

pip_install -r "${REPO_ROOT}/requirements.txt"
assert_torch_stack

pip_install numpydantic==1.9.0 --no-deps
assert_torch_stack

# flash-attn: prebuilt wheel preferred. Skip entirely if 2.8.3 is already
# installed (the wheel is 244MB and proxies can throttle large downloads).
if "${PYTHON_BIN}" - <<'PY'
import importlib.metadata as md
import sys

sys.exit(0 if md.version("flash-attn") == "2.8.3" else 1)
PY
then
  echo "flash-attn 2.8.3 already installed, skipping download."
else
  if [[ -z "${FLASH_ATTN_WHEEL}" ]]; then
    echo "Downloading flash-attn prebuilt wheel for torch2.8+cu12+py312 ..."
    FLASH_ATTN_WHEEL="${TMP_DIR}/${FLASH_ATTN_ASSET}"
    if ! download_github_url "${FLASH_ATTN_GITHUB_URL}" "${FLASH_ATTN_WHEEL}"; then
      echo "flash-attn wheel download failed from all mirrors." >&2
      echo "Download it manually and pass --flash-attn-wheel PATH, asset name:" >&2
      echo "  ${FLASH_ATTN_ASSET}" >&2
      exit 1
    fi
  fi
  pip_install --no-deps "${FLASH_ATTN_WHEEL}"
  # flash_attn imports torch internally, so this can be OOM-killed on tight
  # no-GPU instances; treat a kill as a warning instead of aborting.
  if ! "${PYTHON_BIN}" - <<'PY'
import flash_attn
print("flash_attn", getattr(flash_attn, "__version__", "unknown"))
PY
  then
    echo "[WARN] flash_attn import check failed (possibly OOM-killed); verify after switching to GPU mode." >&2
  fi
fi
assert_torch_stack

# lerobot's sdist lives on codeload.github.com (blocked from CN), so fetch
# it through the proxy list first, then install the local tarball.
LEROBOT_TARBALL="${TMP_DIR}/lerobot-v0.4.2.tar.gz"
if ! download_github_url "${LEROBOT_URL}" "${LEROBOT_TARBALL}"; then
  echo "lerobot tarball download failed from all mirrors." >&2
  exit 1
fi
pip_install --no-deps "${LEROBOT_TARBALL}"
assert_torch_stack

pip_install -e "${REPO_ROOT}" --no-deps
assert_torch_stack

pip_install -r "${REPO_ROOT}/requirements-depth.txt"
assert_torch_stack
# mlflow/depth dependencies can pull broad transitive requirements. Restore
# stableVLA's pinned core stack after resolving those runtime dependencies.
pip_install -r "${REPO_ROOT}/requirements.txt"
pip_install numpydantic==1.9.0 --no-deps
assert_torch_stack
# Local depth packages are installed so their console entry points and
# package layout register, but MoGe's unpinned transitive deps
# (huggingface_hub/numpy/opencv/gradio) are restored afterwards from
# requirements.txt. utils3d comes from MoGe's git dependency (no local
# morgbd_clean/3rd/utils3d copy exists in this checkout).
pip_install -e "${REPO_ROOT}/lingbotvla/models/vla/vision_models/lingbot-depth" --no-deps
# MoGe declares git+https deps on GitHub (blocked from CN). Pre-install each
# from its pinned-commit tarball via the proxy list; pip then sees the
# requirements satisfied and skips the git clones.
for dep in \
  "utils3d|EasternJournalist/utils3d|3fab839f0be9931dac7c8488eb0e1600c236e183" \
  "pipeline|EasternJournalist/pipeline|866f059d2a05cde05e4a52211ec5051fd5f276d6"
do
  IFS='|' read -r name repo commit <<<"${dep}"
  tarball="${TMP_DIR}/${name}-${commit:0:7}.tar.gz"
  if download_github_url "https://github.com/${repo}/archive/${commit}.tar.gz" "${tarball}"; then
    pip_install "${tarball}"
  else
    echo "[WARN] ${name} download failed; the MoGe install below will try a direct git clone and may hang/fail." >&2
  fi
done
pip_install -e "${REPO_ROOT}/lingbotvla/models/vla/vision_models/MoGe"
assert_torch_stack
pip_install -r "${REPO_ROOT}/requirements.txt"
pip_install numpydantic==1.9.0 --no-deps
assert_torch_stack

# Heavy imports can be OOM-killed on tight no-GPU instances; warn, don't abort.
if ! "${PYTHON_BIN}" - <<'PY'
import cv2
import accelerate
import mlflow
import trimesh
import moge
import mdm
import utils3d

print("depth imports ok")
PY
then
  echo "[WARN] depth import check failed (possibly OOM-killed); verify after switching to GPU mode." >&2
fi
pip_install huggingface_hub==0.34.0
if ! python -m pip check; then
  echo "[WARN] pip check reported dependency metadata issues." >&2
  echo "[WARN] lerobot and depth subpackages are installed with --no-deps intentionally to preserve training pins." >&2
fi

echo "Environment installed into: $("${PYTHON_BIN}" -c 'import sys; print(sys.executable)')"
echo "[NOTE] GPU not verified (no-GPU mode). After switching to GPU mode run:"
echo "  python -c 'import torch, flash_attn; print(torch.cuda.is_available())'"
