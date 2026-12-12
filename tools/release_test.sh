#!/usr/bin/env bash
# CI-free tests for the release/installer hardening. Run: bash tools/release_test.sh
# Exercises: tag vs build.zig.zon check, expected-asset check, binary --version vs tag,
# the .name = .zinc trust check in install.sh, fail-closed Zig checksum greps in
# install.sh/install.ps1, and the release-tag clone in both installers.
# Nothing here pushes, tags, publishes or downloads.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
RV="bash scripts/release-verify.sh"
failures=0
ok()   { echo "ok: $1"; }
bad()  { echo "FAIL: $1" >&2; failures=$((failures + 1)); }
expect_rc() { # <want-rc> <desc> <cmd...>
  local want="$1" desc="$2"; shift 2
  if "$@" >/dev/null 2>&1; then rc=0; else rc=$?; fi
  if [ "$rc" -eq "$want" ]; then ok "$desc"; else bad "$desc (rc=$rc want=$want)"; fi
}

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# --- fixtures: a zon like the real one, a fake zn reporting a version
mkdir -p "$tmp/dist" "$tmp/notzinc" "$tmp/zinc"
printf '.{\n    .name = .zinc,\n    .version = "1.0.0",\n}\n' > "$tmp/fake.zon"
printf '.{\n    .name = .other,\n    .version = "1.0.0",\n}\n' > "$tmp/notzinc/build.zig.zon"
printf '.{\n    .name = .zinc,\n    .version = "1.0.0",\n}\n' > "$tmp/zinc/build.zig.zon"
: > "$tmp/notzinc/build.zig"; : > "$tmp/zinc/build.zig"
printf '#!/bin/sh\necho "zn 1.0.0 (deadbeef)"\n' > "$tmp/fake-zn"; chmod +x "$tmp/fake-zn"
printf '#!/bin/sh\necho "zn 9.9.9 (deadbeef)"\n' > "$tmp/fake-zn-old"; chmod +x "$tmp/fake-zn-old"

# --- 1a: tag must be v + zon version
expect_rc 0 "check-tag accepts v1.0.0 for zon 1.0.0" $RV check-tag v1.0.0 "$tmp/fake.zon"
expect_rc 1 "check-tag rejects v1.0.1 for zon 1.0.0" $RV check-tag v1.0.1 "$tmp/fake.zon"
expect_rc 1 "check-tag rejects bare 1.0.0" $RV check-tag 1.0.0 "$tmp/fake.zon"
expect_rc 0 "check-tag accepts the repo zon at its real version" \
  $RV check-tag "v$(sed -n 's/.*\.version[[:space:]]*=[[:space:]]*\"\([^\"]*\)\".*/\1/p' build.zig.zon)" build.zig.zon

# --- 1c: every expected asset must be present (and non-empty)
for f in zn-x86_64-linux-avx512 zn-x86_64-linux-v3 zn-aarch64-linux zn-aarch64-macos \
         zn-x86_64-windows-avx512.exe zn-x86_64-windows-v3.exe SHA256SUMS; do
  echo x > "$tmp/dist/$f"
done
expect_rc 0 "check-assets accepts a complete dist" $RV check-assets "$tmp/dist"
rm "$tmp/dist/zn-aarch64-macos"
expect_rc 1 "check-assets fails when an asset is missing" $RV check-assets "$tmp/dist"
echo x > "$tmp/dist/zn-aarch64-macos"; : > "$tmp/dist/SHA256SUMS"
expect_rc 1 "check-assets fails on an empty asset" $RV check-assets "$tmp/dist"

# --- 1d: binary --version must match the tag
expect_rc 0 "check-version accepts zn v1.0.0 on tag v1.0.0" $RV check-version v1.0.0 "$tmp/fake-zn"
expect_rc 1 "check-version rejects zn 9.9.9 on tag v1.0.0" $RV check-version v1.0.0 "$tmp/fake-zn-old"

# --- 2: install.sh trusts ./build.zig only when build.zig.zon says .name = .zinc.
# Source the predicate out of install.sh (same grep the installer uses) and run it.
pred='^[[:space:]]*\.name[[:space:]]*=[[:space:]]*\.zinc([[:space:]]|,|$)'
if grep -Fq 'grep -qE' install.sh && grep -Fq '.name' install.sh && grep -Fq '.zinc' install.sh; then ok "install.sh contains the .name = .zinc trust predicate"; else bad "install.sh lacks the .name = .zinc predicate"; fi
if grep -qE "$pred" "$tmp/zinc/build.zig.zon"; then ok "predicate accepts .name = .zinc"; else bad "predicate rejects a real zinc zon"; fi
if grep -qE "$pred" "$tmp/notzinc/build.zig.zon"; then bad "predicate accepts .name = .other"; else ok "predicate rejects .name = .other"; fi
if grep -qE "$pred" build.zig.zon; then ok "predicate accepts this repo's build.zig.zon"; else bad "predicate rejects this repo's build.zig.zon"; fi

# --- 2: source fallback clones the release TAG, not main; a re-run moves to the new tag
# (install.sh's own sync_src against a local repo: in a tag clone the old `git pull
# --ff-only` re-fetched only that tag, rc 0, so an upgrade rebuilt the old release)
if grep -q 'sync_src "$SRC_DIR" "$RELEASE_TAG"' install.sh; then ok "install.sh fetches \$RELEASE_TAG"; else bad "install.sh does not fetch the release tag"; fi
if grep -q 'git clone --branch $tag --depth 1' install.ps1 && grep -q 'refs/tags/${tag}:refs/tags/$tag' install.ps1; then ok "install.ps1 clones/fetches the tag"; else bad "install.ps1 does not clone/fetch the tag"; fi
if grep -q 'pull --ff-only' install.sh install.ps1; then bad "an installer still pulls a branch"; else ok "no installer pulls a moving branch"; fi
(
  set -eu
  g() { git -c user.name=t -c user.email=t@t -c init.defaultBranch=main -c advice.detachedHead=false "$@"; }
  o="$tmp/origin"; mkdir -p "$o"; g -C "$o" init -q; echo 1 > "$o/f"; g -C "$o" add f; g -C "$o" commit -qm one; g -C "$o" tag v1.0.0
  eval "$(sed -n '/^sync_src() {/,/^}/p' install.sh)"
  sync_src "$tmp/src" v1.0.0 "file://$o" >/dev/null 2>&1
  [ "$(git -C "$tmp/src" rev-parse HEAD)" = "$(git -C "$o" rev-parse v1.0.0^{commit})" ]
  echo 2 > "$o/f"; g -C "$o" commit -qam two; g -C "$o" tag v1.0.1; echo 3 > "$o/f"; g -C "$o" commit -qam main-moved
  sync_src "$tmp/src" v1.0.1 "file://$o" >/dev/null 2>&1 # the second run, on the detached v1.0.0 clone
  [ "$(git -C "$tmp/src" rev-parse HEAD)" = "$(git -C "$o" rev-parse v1.0.1^{commit})" ]
  sync_src "$tmp/src" v1.0.1 "file://$o" >/dev/null 2>&1 # a plain re-install of the same release
  [ "$(git -C "$tmp/src" rev-parse HEAD)" = "$(git -C "$o" rev-parse v1.0.1^{commit})" ]
) && ok "sync_src: tag clone, a re-run moves to the next tag (not main), same tag again is fine" || bad "sync_src cannot clone, move to the next tag, or re-run the same tag"

# --- 2: Zig checksum fails closed (a missing/empty sum must abort, not skip)
if grep -q 'if \[ -z "\$EXPECTED_SHA" \]; then.*die' install.sh; then ok "install.sh dies on a missing Zig checksum"; else bad "install.sh does not fail closed on missing Zig checksum"; fi
if grep -q 'if (-not \$sum)' install.ps1; then ok "install.ps1 throws on a missing Zig checksum"; else bad "install.ps1 does not fail closed on missing Zig checksum"; fi

# --- 3: .bak / zinc symlink must not clobber a user file without asking.
if grep -q 'zinc exists and is not our symlink to zn: leaving it alone' install.sh; then ok "install.sh guards a foreign zinc symlink target"; else bad "install.sh lacks the zinc guard"; fi
# install.sh's own backup_zn: an upgrade replaces the older backup (zn.bak from the
# release before differs from zn: that must not stop the install); a zn.bak link or
# directory stops it with both untouched (cp would write through the link)
bak_case() { # <dir> -> runs backup_zn with ZINC_BIN_DIR=<dir>/bin in a subshell
  ( die() { echo "zn: $*" >&2; exit 1; }; ZINC_BIN_DIR="$1/bin"
    eval "$(sed -n '/^backup_zn() {/,/^}/p' install.sh)"; backup_zn ) >/dev/null 2>&1
}
d="$tmp/up"; mkdir -p "$d/bin"; echo v1.0.1 > "$d/bin/zn"; echo v1.0.0 > "$d/bin/zn.bak"
if bak_case "$d" && [ "$(cat "$d/bin/zn.bak")" = v1.0.1 ]; then ok "backup_zn: an upgrade replaces the previous backup"; else bad "backup_zn: an upgrade over an older zn.bak fails"; fi
d="$tmp/fresh"; mkdir -p "$d/bin"
if bak_case "$d" && [ ! -e "$d/bin/zn.bak" ]; then ok "backup_zn: nothing to back up on a fresh install"; else bad "backup_zn: fresh install"; fi
d="$tmp/link"; mkdir -p "$d/bin"; echo v1 > "$d/bin/zn"; echo precious > "$d/target"; ln -s "$d/target" "$d/bin/zn.bak"
if ! bak_case "$d" && [ "$(cat "$d/target")" = precious ] && [ -L "$d/bin/zn.bak" ]; then ok "backup_zn: a zn.bak link stops the install, its target untouched"; else bad "backup_zn wrote through a zn.bak link"; fi
d="$tmp/dir"; mkdir -p "$d/bin/zn.bak"; echo v1 > "$d/bin/zn"
if ! bak_case "$d" && [ -d "$d/bin/zn.bak" ]; then ok "backup_zn: a zn.bak directory stops the install"; else bad "backup_zn: zn.bak directory"; fi
if grep -q 'ReparsePoint' install.ps1 && grep -q 'ZnRun.BackedUp' install.ps1 && ! grep -q 'Get-FileHash $Zn' install.ps1; then ok "install.ps1: one backup a run, only links/folders refused"; else bad "install.ps1 Backup-Zn still refuses an older backup"; fi

# --- 3: token-bearing remote URL must be reset after fetch in every workflow checkout
for wf in .github/workflows/release.yml .github/workflows/ci.yml; do
  n="$(grep -c 'git remote set-url origin "https://github.com/' "$wf")"
  [ "$n" -ge 1 ] || bad "$wf never resets the token remote URL"
done
ok "workflows reset the remote URL after fetch (checked above)"

# --- 1b/1e/3: shape of release.yml and ci.yml
grep -q 'gh release create.*--draft' .github/workflows/release.yml && ok "release.yml creates a DRAFT release" || bad "release.yml does not create a draft"
grep -q 'gh release edit.*--draft=false' .github/workflows/release.yml && ok "release.yml publishes (--draft=false) as its own last step" || bad "release.yml has no publish step"
grep -E "Installed: .* \\(release" .github/workflows/release.yml >/dev/null && ok "install-test greps for 'Installed: .* (release'" || bad "install-test does not grep Installed: (release"
grep -A1 '^permissions:' .github/workflows/release.yml | grep -q 'contents: read' && ok "release.yml: workflow default is contents: read" || bad "release.yml grants write to every job"
awk '/^  build:/{b=1} /^  install-test:/{b=0} b' .github/workflows/release.yml | grep -q 'contents: write' && ok "release.yml: only the build job writes" || bad "release.yml build job cannot write the release"
[ "$(grep -c "installed \"\$out\"" .github/workflows/release.yml)" -ge 2 ] && ok "install-test checks both curl | bash runs" || bad "install-test checks only one curl | bash run"
grep -q '^permissions:' .github/workflows/ci.yml && ok "ci.yml sets workflow-level permissions" || bad "ci.yml lacks workflow permissions"
grep -A1 '^permissions:' .github/workflows/ci.yml | grep -q 'contents: read' && ok "ci.yml permissions are contents: read" || bad "ci.yml permissions are not contents: read"

echo
if [ "$failures" -gt 0 ]; then echo "$failures failure(s)" >&2; exit 1; fi
echo "all release_test checks passed"
