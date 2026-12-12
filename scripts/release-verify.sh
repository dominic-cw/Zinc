#!/usr/bin/env bash
# Release gates shared by .github/workflows/release.yml and tools/release_test.sh.
#   release-verify.sh check-tag <tag> <build.zig.zon>   tag must be v<zon version>
#   release-verify.sh check-assets <dist-dir>           every expected asset present
#   release-verify.sh check-version <tag> <binary>      <binary> --version must report <tag>
# Exits non-zero (fails the step) on the first problem; 2 on usage errors.
set -euo pipefail

fail() { echo "release-verify: $*" >&2; exit 1; }
usage() { echo "usage: $0 check-tag <tag> <zon> | check-assets <dir> | check-version <tag> <binary>" >&2; exit 2; }

zon_version() {
  sed -n 's/.*\.version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$1" | head -n1
}

case "${1:-}" in
  check-tag)
    [ $# -eq 3 ] || usage
    [ -f "$3" ] || fail "no such file: $3"
    ver="$(zon_version "$3")"
    [ -n "$ver" ] || fail "no .version in $3"
    [ "$2" = "v$ver" ] || fail "tag '$2' != 'v$ver' (version in $3): bump build.zig.zon or retag"
    echo "ok: tag $2 matches $3 version $ver" ;;
  check-assets)
    [ $# -eq 2 ] || usage
    [ -d "$2" ] || fail "no such directory: $2"
    missing=0
    for f in zn-x86_64-linux-avx512 zn-x86_64-linux-v3 zn-aarch64-linux zn-aarch64-macos \
             zn-x86_64-windows-avx512.exe zn-x86_64-windows-v3.exe SHA256SUMS; do
      if [ ! -s "$2/$f" ]; then echo "release-verify: missing asset: $2/$f" >&2; missing=1; fi
    done
    [ "$missing" -eq 0 ] || fail "expected release assets are missing (see above); refusing to publish"
    echo "ok: all expected assets present in $2" ;;
  check-version)
    [ $# -eq 3 ] || usage
    [ -x "$3" ] || fail "not executable: $3"
    out="$("$3" --version)" || fail "'$3 --version' failed"
    got="$(printf '%s\n' "$out" | awk 'NR==1{print $2}')"
    [ -n "$got" ] || fail "cannot parse version from '$out'"
    [ "v$got" = "$2" ] || fail "'$3 --version' reports v$got, tag is $2"
    echo "ok: $3 --version reports $2" ;;
  *) usage ;;
esac
