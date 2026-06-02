#!/bin/bash
# ============================================================
# CEMU build script
# 构建脚本 — 所有临时文件在 /tmp 中，项目目录保持干净
# ============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
BUILD_TEMP="/tmp/cemu-build-$$"
OUTPUT_DIR="$PROJECT_DIR/build_output"

# 激活 venv（安装 build 工具）
echo "[Build] Activating venv..."
source "$VENV_DIR/bin/activate"
pip install -q build 2>/dev/null

# 创建临时构建目录
echo "[Build] Copying source to $BUILD_TEMP ..."
mkdir -p "$BUILD_TEMP"
cp -r "$PROJECT_DIR/." "$BUILD_TEMP/"
rm -rf "$BUILD_TEMP/.venv" "$BUILD_TEMP/build_output" "$BUILD_TEMP/dist" "$BUILD_TEMP/output"

# 在临时目录中构建
echo "[Build] Building..."
cd "$BUILD_TEMP"
python -m build . --outdir "$BUILD_TEMP/dist" 2>&1

# 复制产物到项目目录
mkdir -p "$OUTPUT_DIR"
cp "$BUILD_TEMP/dist/"*.whl "$OUTPUT_DIR/"
cp "$BUILD_TEMP/dist/"*.tar.gz "$OUTPUT_DIR/"

# 清理
echo "[Build] Cleaning up..."
rm -rf "$BUILD_TEMP"

echo "[Build] Done. Artifacts in: $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"
