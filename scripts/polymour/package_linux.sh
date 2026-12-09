#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Build a portable Linux tarball (Wayland + X11) for Polymour.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

ARCH="${ARCH:-$(uname -m)}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
STAGE_NAME="polymour-linux-$ARCH"
STAGE_DIR="$OUT_DIR/$STAGE_NAME"

echo "==> Building Polymour for Linux ($ARCH)..."
cargo build --release -p polymour

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/bin" "$STAGE_DIR/share/polymour" "$STAGE_DIR/share/applications"

cp target/release/polymour "$STAGE_DIR/bin/polymour"
chmod +x "$STAGE_DIR/bin/polymour"

cp -R apps/polymour/python "$STAGE_DIR/share/polymour/python"
find "$STAGE_DIR/share/polymour/python" -name "__pycache__" -type d -exec rm -rf {} +
cp LICENSE "$STAGE_DIR/LICENSE"

cat > "$STAGE_DIR/share/applications/polymour.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Polymour
Comment=Pure-Rust 3D creation suite compatible with Blender workflows and bpy scripts
Exec=polymour %f
Terminal=false
Categories=Graphics;3DGraphics;
MimeType=application/x-blender;model/gltf-binary;model/gltf+json;model/obj;model/stl;
DESKTOP

TAR_PATH="$OUT_DIR/$STAGE_NAME.tar.gz"
rm -f "$TAR_PATH"
tar -C "$OUT_DIR" -czf "$TAR_PATH" "$STAGE_NAME"

echo "==> Packaged $STAGE_DIR"
echo "==> Archive: $TAR_PATH"
