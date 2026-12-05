#!/usr/bin/env bash
# Build the macOS app: dist/ExrConverter.app (+ dist/ExrConverter-macos-<arch>.zip)
# Needs internet on the build Mac only. The app itself works offline.
#   PYTHON=python3.11 bash packaging/build_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
ARCH=$(uname -m)   # arm64 (Apple Silicon) or x86_64 (Intel)

"$PY" -m venv .venv-build
# shellcheck disable=SC1091
. .venv-build/bin/activate
python -m pip install -q -U pip
# imageio-ffmpeg ships a self-contained macOS ffmpeg (with libx264 and ProRes) for each architecture.
python -m pip install -q -r requirements.txt pyinstaller pytest imageio-ffmpeg

echo "== unit tests"
python -m pytest -q tests

mkdir -p build_deps
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
cp "$FF" build_deps/ffmpeg
chmod +x build_deps/ffmpeg
build_deps/ffmpeg -hide_banner -version | head -1
build_deps/ffmpeg -hide_banner -encoders 2>/dev/null | grep -E "libx264 |prores_ks" || {
  echo "ffmpeg is missing libx264 or prores_ks" >&2; exit 1; }

echo "== self-test from source"
rm -rf /tmp/exrconv_selftest_src
EXRCONV_FFMPEG="$PWD/build_deps/ffmpeg" QT_QPA_PLATFORM=offscreen python run.py --selftest /tmp/exrconv_selftest_src

echo "== pyinstaller"
VERSION=$(python -c "import exr_converter; print(exr_converter.__version__)")
mkdir -p build
echo "VERSION = '$VERSION'" > build/exr_converter_version.py
PYTHONPATH=build pyinstaller --noconfirm --clean --distpath dist --workpath build/pyi packaging/exr_converter.spec

APP=dist/ExrConverter.app
{
  echo "EXR Converter $VERSION macOS $ARCH build $(date -u +%Y-%m-%dT%H:%MZ) commit ${GITHUB_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
  echo; echo "ffmpeg:"; build_deps/ffmpeg -hide_banner -version | head -1
  echo; echo "Python packages:"; python -m pip freeze
} > "$APP/Contents/Resources/BUILD_INFO.txt"

echo "== self-test of the built app"
rm -rf /tmp/exrconv_selftest
PYTHONUNBUFFERED=1 QT_QPA_PLATFORM=offscreen "$APP/Contents/MacOS/ExrConverter" --selftest /tmp/exrconv_selftest

echo "== zip"
rm -f "dist/ExrConverter-macos-$ARCH.zip"
ditto -c -k --keepParent "$APP" "dist/ExrConverter-macos-$ARCH.zip"
ls -la dist/
