#!/usr/bin/env bash
# Build deterministic libmypaint 1.6.1 (ISC) + rcb_mypaint.c shim into $PREFIX (default: $ROBOT_HOME/mypaint)
# with no sudo. Mirrors Embodied First Exam's images/robopaint/Dockerfile (calloc determinism patch, single-threaded).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROBOT_HOME="${ROBOT_HOME:-$HOME/robot-cell}"
PREFIX="${1:-${RCB_MYPAINT_PREFIX:-$ROBOT_HOME/mypaint}}"
SHIM_SRC="$ROOT/scripts/robopaint/rcb_mypaint.c"

LIBMYPAINT_URL="https://github.com/mypaint/libmypaint/releases/download/v1.6.1/libmypaint-1.6.1.tar.xz"
LIBMYPAINT_SHA256="741754f293f6b7668f941506da07cd7725629a793108bb31633fb6c3eae5315f"
JSONC_URL="https://github.com/json-c/json-c/archive/refs/tags/json-c-0.18-20240915.tar.gz"
JSONC_SHA256="3112c1f25d39eca661fe3fc663431e130cc6e2f900c081738317fba49d29e298"

if [ ! -f "$SHIM_SRC" ]; then
    echo "missing shim source: $SHIM_SRC" >&2
    exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/robopaint-mypaint-XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$PREFIX"

export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PREFIX/lib64/pkgconfig:${PKG_CONFIG_PATH:-}"

if ! pkg-config --exists json-c; then
    echo "==> building json-c 0.18 into $PREFIX (no system json-c headers)"
    curl -LsSf -o "$TMP/json-c.tar.gz" "$JSONC_URL"
    echo "$JSONC_SHA256  $TMP/json-c.tar.gz" | sha256sum -c -
    tar -xzf "$TMP/json-c.tar.gz" -C "$TMP"
    cmake -S "$TMP/json-c-json-c-0.18-20240915" -B "$TMP/json-c-build" \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 >/dev/null
    cmake --build "$TMP/json-c-build" -j4 >/dev/null
    cmake --install "$TMP/json-c-build" >/dev/null
fi

echo "==> downloading and patching libmypaint 1.6.1"
curl -LsSf -o "$TMP/libmypaint.tar.xz" "$LIBMYPAINT_URL"
echo "$LIBMYPAINT_SHA256  $TMP/libmypaint.tar.xz" | sha256sum -c -
tar -xf "$TMP/libmypaint.tar.xz" -C "$TMP"
cd "$TMP/libmypaint-1.6.1"

# Upstream RoboPaint determinism patch: calloc zero-initialises MyPaintBrush and smudge buckets
sed -i 's|MyPaintBrush \*self = (MyPaintBrush \*)malloc(sizeof(MyPaintBrush));|MyPaintBrush *self = (MyPaintBrush *)calloc(1, sizeof(MyPaintBrush));|; s|float \*bucket_array = malloc(num_smudge_buckets \* SMUDGE_BUCKET_SIZE \* sizeof(float));|float *bucket_array = calloc((size_t)num_smudge_buckets * SMUDGE_BUCKET_SIZE, sizeof(float));|' mypaint-brush.c
grep -q "calloc(1, sizeof(MyPaintBrush))" mypaint-brush.c
grep -q "bucket_array = calloc" mypaint-brush.c

echo "==> configuring and building libmypaint 1.6.1 (single-threaded)"
./configure --prefix="$PREFIX" --disable-introspection --without-glib --disable-i18n --disable-docs --disable-openmp \
    LDFLAGS="-Wl,-rpath,$PREFIX/lib" >/dev/null
make -j4 >/dev/null
make install >/dev/null
cp COPYING "$PREFIX/COPYING.libmypaint"

echo "==> building librcbmypaint.so"
gcc -O2 -Wall -shared -fPIC -o "$PREFIX/lib/librcbmypaint.so" "$SHIM_SRC" \
    -I"$PREFIX/include/libmypaint" -L"$PREFIX/lib" -lmypaint -Wl,-rpath,"$PREFIX/lib"
cp "$SHIM_SRC" "$PREFIX/rcb_mypaint.c"

echo "==> built: $PREFIX/lib/librcbmypaint.so"
