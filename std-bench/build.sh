#!/bin/bash
# Build std + alloctests benches for several retain variants on top of one upstream commit,
# using CI-built rustc (download-rustc), then time the retain benches interleaved.
# Usage: build.sh <workdir>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$1
UPSTREAM=86d5c8df52461bba29bed242958a630b04da5fe4
TARGET=aarch64-unknown-linux-gnu
mkdir -p "$WORK"
cd "$WORK"

if [ ! -d rust/.git ]; then
  git init -q rust
  git -C rust remote add origin https://github.com/rust-lang/rust.git
  git -C rust fetch -q --depth 1 origin "$UPSTREAM"
  git -C rust checkout -q FETCH_HEAD
fi
cd rust
git log -1 --format='upstream: %H %s' | cat

variant_files() { # variant -> modify library/ in place
  local v=$1
  git checkout -q -- library
  git clean -fdq library
  if [ "$v" != before ]; then
    cp "$HERE/files/retain.rs" library/alloc/src/collections/retain.rs
    cp "$HERE/files/vec_mod.rs" library/alloc/src/vec/mod.rs
  fi
  case $v in
    c256) sed -i -e 's/^    pub(super) const MIN_SVE_SIZE_\([1248]\): usize = [0-9]*;/    pub(super) const MIN_SVE_SIZE_\1: usize = 256;/' \
                 -e 's/^    const CHUNK_SIZE: usize = 64;/    const CHUNK_SIZE: usize = 256;/' library/alloc/src/collections/retain.rs ;;
    c64)  sed -i -e 's/^    pub(super) const MIN_SVE_SIZE_\([1248]\): usize = [0-9]*;/    pub(super) const MIN_SVE_SIZE_\1: usize = 64;/' \
                 -e 's/^    const CHUNK_SIZE: usize = 64;/    const CHUNK_SIZE: usize = 256;/' library/alloc/src/collections/retain.rs ;;
  esac
  # Make library/ differ from upstream in every variant so std is always rebuilt locally with the
  # requested target features instead of reusing the CI-built std.
  printf '\n' >> library/alloc/src/lib.rs
}

for v in before after c256 c64 scalar; do
  echo "=== build $v"
  variant_files $v
  # `before` has no retain.rs yet; `|| true` keeps that from tripping pipefail.
  { grep -nE "MIN_SVE_SIZE_[1248]: usize|const CHUNK_SIZE" library/alloc/src/collections/retain.rs 2>/dev/null | tr '\n' ' '; } || true
  echo
  feat="+sve"; [ $v = scalar ] && feat="-sve"
  mkdir -p "$WORK/$v"
  cat > "$WORK/$v/bootstrap.toml" <<EOF
profile = "library"
change-id = "ignore"
[build]
build-dir = "$WORK/$v/build"
[rust]
download-rustc = true
[target.$TARGET]
rustflags = ["-Ctarget-feature=$feat"]
EOF
  sha256sum library/alloc/src/collections/retain.rs library/alloc/src/vec/mod.rs 2>/dev/null | tee "$WORK/$v/source-sha256.log" || true
  # GITHUB_ACTIONS/CI make bootstrap use CI-specific upstream detection that needs more history.
  env -u GITHUB_ACTIONS -u CI python3 x.py bench library/alloctests --stage 1 --config "$WORK/$v/bootstrap.toml" \
      --test-args __build_only_no_match__ > "$WORK/$v/build.log" 2>&1 || { tail -40 "$WORK/$v/build.log"; exit 1; }
  grep -iE "download|Building stage1 library|Compiling (core|alloc|std) " "$WORK/$v/build.log" | head -6 || true
  { grep -oE 'Running benches/lib.rs \([^)]*\)' "$WORK/$v/build.log" | sed -E 's/.*\((.*)\)/\1/' | tail -1 > "$WORK/$v/bin.txt"; } || true
  echo "bin: $(cat "$WORK/$v/bin.txt")"
  # Sanity check: SVE variants must contain the compact kernel, the scalar one must not.
  echo "compact instructions in bench binary: $(objdump -d --no-show-raw-insn "$(cat "$WORK/$v/bin.txt")" | grep -cE '\scompact\s' || true)"
done
git checkout -q -- library
