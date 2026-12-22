#!/usr/bin/env bash
#
# pack_branch_patch.sh —— 把分支相对基线的全部修改打成一个 patch 包
#
# 默认行为（等价于手动执行）：
#   git diff --binary main...<当前分支> > <当前分支>.patch
# 并在临时 git worktree 中对补丁做一次干净的应用校验。
#
# 用法示例：
#   ./pack_branch_patch.sh                                  # 当前分支 vs main，输出 kuavo_vla.patch
#   ./pack_branch_patch.sh -b main -B kuavo_vla             # 显式指定基线与分支
#   ./pack_branch_patch.sh -o /tmp/kuavo.patch              # 指定输出文件
#   ./pack_branch_patch.sh -f mbox                          # 保留每个提交信息（git am 可回放的 mbox）
#   ./pack_branch_patch.sh --no-verify                      # 跳过临时 worktree 应用校验
#
# 应用补丁：
#   git apply xxx.patch          # 单个合并 diff（默认格式）
#   git am xxx.mbox              # mbox 格式，逐提交回放（-f mbox）

set -euo pipefail

# ----------------------------- 默认参数 -----------------------------
BASE="main"          # 基线分支 / tag / commit
BRANCH=""            # 待打包分支，空则取当前 HEAD
OUTPUT=""            # 输出补丁路径，空则输出到仓库根目录 <分支名>.patch
FORMAT="diff"        # diff = 单个合并补丁；mbox = format-patch 提交序列
VERIFY=1             # 是否在临时 worktree 中校验补丁可应用

# ----------------------------- 帮助信息 -----------------------------
usage() {
    cat <<'EOF'
用法: ./pack_branch_patch.sh [选项]

把指定分支相对基线（默认 main）的所有提交差异打包成一个 patch 文件，
并默认在临时 worktree 中校验补丁能否干净应用。

选项:
  -b, --base <ref>      基线分支 / tag / commit（默认: main）
  -B, --branch <ref>    待打包分支（默认: 当前所在分支）
  -o, --output <path>   输出补丁路径（默认: <仓库根>/<分支名>.patch；
                        mbox 格式建议以 .mbox 结尾）
  -f, --format <fmt>    补丁格式:
                          diff  单个合并 diff，可用 git apply / patch -p1（默认）
                          mbox  保留全部提交信息，可用 git am 逐个回放
      --no-verify       跳过临时 worktree 应用校验
  -h, --help            显示本帮助

示例:
  ./pack_branch_patch.sh
  ./pack_branch_patch.sh -b origin/main -B kuavo_vla -o kuavo_vla.patch
  ./pack_branch_patch.sh -f mbox -o kuavo_vla.mbox
EOF
}

# ----------------------------- 参数解析 -----------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--base)
            [[ $# -ge 2 ]] || { echo "❌ $1 需要一个参数"; exit 1; }
            BASE="$2"; shift 2 ;;
        -B|--branch)
            [[ $# -ge 2 ]] || { echo "❌ $1 需要一个参数"; exit 1; }
            BRANCH="$2"; shift 2 ;;
        -o|--output)
            [[ $# -ge 2 ]] || { echo "❌ $1 需要一个参数"; exit 1; }
            OUTPUT="$2"; shift 2 ;;
        -f|--format)
            [[ $# -ge 2 ]] || { echo "❌ $1 需要一个参数"; exit 1; }
            FORMAT="$2"; shift 2 ;;
        --no-verify)
            VERIFY=0; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "❌ 未知参数: $1"
            echo
            usage
            exit 1 ;;
    esac
done

if [[ "$FORMAT" != "diff" && "$FORMAT" != "mbox" ]]; then
    echo "❌ 无效的 --format: ${FORMAT}（只支持 diff 或 mbox）"
    exit 1
fi

# ----------------------------- 环境检查 -----------------------------
CALLER_DIR="$PWD"

if ! ROOT="$(git rev-parse --show-toplevel 2>/dev/null)"; then
    echo "❌ 当前目录不在 git 仓库内: $CALLER_DIR"
    exit 1
fi
cd "$ROOT"

# 未显式指定分支时，使用当前 HEAD（ detached HEAD 时得到 "HEAD"）
if [[ -z "$BRANCH" ]]; then
    BRANCH="$(git rev-parse --abbrev-ref HEAD)"
fi

# 校验两个 ref 都能解析为提交
if ! git rev-parse --verify --quiet "${BASE}^{commit}" >/dev/null; then
    echo "❌ 基线 ref 无效或不存在: $BASE"
    exit 1
fi
if ! git rev-parse --verify --quiet "${BRANCH}^{commit}" >/dev/null; then
    echo "❌ 待打包分支/ref 无效或不存在: $BRANCH"
    exit 1
fi

# 三点 diff 的真实基点（base 与 branch 的共同祖先）
MERGE_BASE="$(git merge-base "$BASE" "$BRANCH")"
COMMIT_COUNT="$(git rev-list --count "${MERGE_BASE}..${BRANCH}")"

if [[ "$COMMIT_COUNT" -eq 0 ]]; then
    echo "❌ $BRANCH 相对 $BASE 没有任何新提交（merge-base: ${MERGE_BASE:0:12}），无需打包"
    exit 1
fi

if [[ -z "$(git diff --binary "$MERGE_BASE" "$BRANCH")" ]]; then
    echo "❌ $BRANCH 相对 $BASE 没有任何文件差异，无需打包"
    exit 1
fi

# 工作区有未提交修改时给出提醒（补丁只含已提交内容）
CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" == "$CURRENT_BRANCH" && -n "$(git status --porcelain)" ]]; then
    echo "⚠️  检测到工作区存在未提交的修改，它们不会被包含进补丁。"
    echo "   如需打包这些内容，请先 git commit（或 git stash 后另行处理）。"
    echo
fi

# ----------------------------- 确定输出路径 -----------------------------
if [[ -z "$OUTPUT" ]]; then
    SAFE_BRANCH="$(printf '%s' "$BRANCH" | tr '/ ' '__')"
    EXT="patch"
    [[ "$FORMAT" == "mbox" ]] && EXT="mbox"
    OUTPUT="$ROOT/${SAFE_BRANCH}.${EXT}"
elif [[ "$OUTPUT" != /* ]]; then
    # 用户给的相对路径，按调用时所在目录解析
    OUTPUT="$CALLER_DIR/$OUTPUT"
fi
mkdir -p "$(dirname "$OUTPUT")"

# ----------------------------- 生成补丁 -----------------------------
echo "==================================================="
echo "📦 开始打包分支补丁"
echo "   仓库根目录 : $ROOT"
echo "   基线       : $BASE (merge-base ${MERGE_BASE:0:12})"
echo "   待打包分支 : $BRANCH"
echo "   提交数量   : $COMMIT_COUNT"
echo "   补丁格式   : $FORMAT"
echo "   输出文件   : $OUTPUT"
echo "==================================================="

if [[ "$FORMAT" == "diff" ]]; then
    # 与 git diff main...kuavo_vla 等价：merge-base -> branch 的合并差异
    git diff --binary "$MERGE_BASE" "$BRANCH" > "$OUTPUT"
else
    # 单个 mbox，包含范围内每个提交的作者、日期、message 和 diff
    git format-patch --stdout --binary "${MERGE_BASE}..${BRANCH}" > "$OUTPUT"
fi

if [[ ! -s "$OUTPUT" ]]; then
    echo "❌ 补丁文件为空，打包失败: $OUTPUT"
    exit 1
fi

# ----------------------------- 应用校验 -----------------------------
TMP_WT=""
cleanup() {
    if [[ -n "$TMP_WT" && -d "$TMP_WT" ]]; then
        git worktree remove --force "$TMP_WT" >/dev/null 2>&1 || rm -rf "$TMP_WT"
    fi
}
trap cleanup EXIT

if [[ "$VERIFY" -eq 1 ]]; then
    TMP_WT="$(mktemp -d "${TMPDIR:-/tmp}/branch-patch-check.XXXXXX")"
    echo "🔍 正在临时 worktree 中校验补丁可应用性 ..."
    git worktree add --quiet --detach "$TMP_WT" "$MERGE_BASE"

    if [[ "$FORMAT" == "diff" ]]; then
        if git -C "$TMP_WT" apply --check "$OUTPUT"; then
            echo "✅ 校验通过：git apply --check 干净应用到 ${MERGE_BASE:0:12}"
        else
            echo "❌ 校验失败：补丁无法干净应用到 ${MERGE_BASE:0:12}，请检查差异"
            exit 1
        fi
    else
        # mbox 用 git am 真实回放（临时 worktree 用后即删），补上临时提交身份
        if git -C "$TMP_WT" \
            -c user.name="patch-check" \
            -c user.email="patch-check@example.com" \
            am --3way --quiet < "$OUTPUT"; then
            echo "✅ 校验通过：git am 在 ${MERGE_BASE:0:12} 上成功回放 $COMMIT_COUNT 个提交"
        else
            echo "❌ 校验失败：mbox 无法通过 git am 回放"
            exit 1
        fi
    fi
fi

# ----------------------------- 结果汇总 -----------------------------
FILE_SIZE="$(du -h "$OUTPUT" | cut -f1)"
if command -v shasum >/dev/null 2>&1; then
    FILE_SHA="$(shasum -a 256 "$OUTPUT" | cut -d' ' -f1)"
else
    FILE_SHA="$(sha256sum "$OUTPUT" | cut -d' ' -f1)"
fi
FILE_LINES="$(wc -l < "$OUTPUT" | tr -d ' ')"

echo
echo "==================================================="
echo "✅ 打包完成"
echo "   文件 : $OUTPUT"
echo "   大小 : $FILE_SIZE ($FILE_LINES 行)"
echo "   SHA256: $FILE_SHA"
echo "---------------------------------------------------"
git diff --stat "$MERGE_BASE" "$BRANCH" | tail -1
echo "==================================================="
echo "在目标仓库（对应基线）应用："
if [[ "$FORMAT" == "diff" ]]; then
    echo "  git apply $(basename "$OUTPUT")        # 仅应用到工作区"
    echo "  git apply --3way $(basename "$OUTPUT") # 允许三方合并"
else
    echo "  git am $(basename "$OUTPUT")           # 逐提交回放"
fi
