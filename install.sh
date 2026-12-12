#!/usr/bin/env bash
# Zinc installer (Linux x86_64/aarch64, macOS Apple Silicon): installs the release
# binary for this machine (checksum verified), or builds zn from source when no
# release fits; then `zn doctor` and `zn setup` (the signed package via `zn pull`,
# or model + experts + MTP head).
#   curl -fsSL https://raw.githubusercontent.com/bybrooklyn/Zinc/main/install.sh | bash
#   ZINC_FROM_SOURCE=1   always build from source
#   ZINC_RELEASE_URL     where the binaries and SHA256SUMS are (default: latest GitHub release)
#   ZINC_BIN_DIR         where zn goes (default: ~/.local/bin)
#   ZINC_SKIP_SETUP=1    install zn, run `zn doctor`, do not run `zn setup`
# Needs bash (the README pipes to bash), curl, and sha256sum (Linux) or shasum
# (macOS). Never sudo; writes only under ZINC_BIN_DIR, the data dir and a temp dir.
set -euo pipefail

if [ -z "${BASH_VERSION:-}" ]; then
  echo "zn: this installer needs bash; pipe it to bash:  curl -fsSL <url> | bash" >&2
  exit 1
fi

# same choice as the binary (config.dataDirName); it cannot be overridden
DATA_DIR="$HOME/.zinc"
if [[ ! -e "$DATA_DIR" && -e "$HOME/.q4z" ]]; then DATA_DIR="$HOME/.q4z"; fi
ZINC_BIN_DIR="${ZINC_BIN_DIR:-$HOME/.local/bin}"
ZINC_RELEASE_URL="${ZINC_RELEASE_URL:-https://github.com/bybrooklyn/Zinc/releases/latest/download}"
ZIG_VER="0.17.1"
ZIG_MIN="0.17.0" # build.zig.zon minimum_zig_version
# bun for the chat UI: a pinned release, checked against these (its SHASUMS256.txt)
BUN_VER="1.4.2"
BUN_SHA_x64="36368faef7527875d5ffa52e53cd48021741f2a83eb6208a8dd64068d422a913"
BUN_SHA_aarch64="54328bbc2d9c8e0c9f892c544d66c57a83b84139e34909e5ee81758f1ac8fda7"
BUN_SHA_darwin_aarch64="90987a3a16d7db556d886ac3d551e7b6d3edf0a1cf43acaed622e8676be1d12f"
MODEL_REPO="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { echo "zn: $*" >&2; exit 1; }

ARCH="$(uname -m)"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
case "$OS" in
  linux) ;;
  darwin) ;;
  *) die "unsupported OS '$OS' ($(uname -s)); on Windows run install.ps1 in PowerShell." ;;
esac

case "$ARCH" in
  x86_64|amd64) ZIG_ARCH="x86_64" ;;
  aarch64|arm64) ZIG_ARCH="aarch64" ;;
  *) die "unsupported CPU arch '$ARCH'" ;;
esac

if [ "$OS" = "darwin" ] && [ "$ZIG_ARCH" = "x86_64" ]; then
  cat >&2 <<'EOF'
zn: Intel Macs are not supported (there is no Intel macOS release binary).
Build from source on this machine instead:
  git clone https://github.com/bybrooklyn/Zinc.git
  cd Zinc && zig build -Dcpu=native --release=fast   # Zig 0.17.1; then copy zig-out/bin/zn onto your PATH
EOF
  exit 1
fi
command -v curl >/dev/null 2>&1 || die "curl is required but not found; install curl and re-run."

mkdir -p "$DATA_DIR/toolchain" "$DATA_DIR/models" "$ZINC_BIN_DIR" ||
  die "cannot create $ZINC_BIN_DIR or the data dir $DATA_DIR"

# The release build this CPU can run: every feature its -Dcpu assumes (cpuinfo spelling).
has_flags() {
  local flags f
  flags=" $(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null | cut -d: -f2) "
  for f in "$@"; do [[ "$flags" == *" $f "* ]] || return 1; done
}
V3_FLAGS="avx avx2 bmi1 bmi2 f16c fma abm movbe xsave sse4_2 popcnt"
V4_FLAGS="$V3_FLAGS avx512f avx512bw avx512cd avx512dq avx512vl avx512_vnni gfni"
release_name() {
  case "$OS:$ZIG_ARCH" in
    darwin:aarch64) echo "zn-aarch64-macos" ;;
    linux:aarch64) echo "zn-aarch64-linux" ;;
    linux:x86_64)
      if has_flags $V4_FLAGS; then echo "zn-x86_64-linux-avx512"
      elif has_flags $V3_FLAGS; then echo "zn-x86_64-linux-v3"
      else return 1; fi ;;
    *) return 1 ;;
  esac
}

# Verify $1 against the $want SHA-256 (sha256sum on Linux, shasum on macOS).
sha256_ok() {
  local file="$1" want="$2" got
  if command -v sha256sum >/dev/null 2>&1; then
    got="$(sha256sum "$file" | cut -d' ' -f1)" || return 1
  elif command -v shasum >/dev/null 2>&1; then
    got="$(shasum -a 256 "$file" | cut -d' ' -f1)" || return 1
  else
    return 1
  fi
  [ "$got" = "$want" ]
}

# Trust a checkout here only if its build.zig.zon says .name = .zinc. Any other
# build.zig (another project, a trap) is not built; the release tag is cloned instead.
is_zinc_checkout() {
  [ -f "$1/build.zig" ] && [ -f "$1/build.zig.zon" ] &&
    grep -qE '^[[:space:]]*\.name[[:space:]]*=[[:space:]]*\.zinc([[:space:]]|,|$)' "$1/build.zig.zon"
}

# The tag the source fallback clones: the release this install came from, so a
# source build matches the release it fell back from (never floating main).
release_tag() {
  case "${ZINC_RELEASE_URL:-}" in
    */releases/download/v*)
      local t="${ZINC_RELEASE_URL##*/releases/download/}"; printf '%s\n' "${t%%/*}" ;;
    *) return 1 ;;
  esac
}
# ZINC_RELEASE_TAG overrides; else derive from a tagged ZINC_RELEASE_URL.
# (The latest-release lookup happens only if a source build actually needs a tag.)
RELEASE_TAG="${ZINC_RELEASE_TAG:-$(release_tag || true)}"
resolve_release_tag() {
  [ -n "$RELEASE_TAG" ] && return 0
  RELEASE_TAG="$(curl -fsSL "https://api.github.com/repos/bybrooklyn/Zinc/releases/latest" 2>/dev/null |
    grep -o '"tag_name"[[:space:]]*:[[:space:]]*"[^"]*"' | head -n1 | cut -d'"' -f4 || true)"
  [ -n "$RELEASE_TAG" ]
}

# The Zinc checkout in $1 at release tag $2 (from $3): a fresh tag clone, or the tag
# fetched into an existing clone and checked out. Never `git pull`: in an earlier run's
# tag clone it re-fetches that same tag (an upgrade rebuilt the old release), and in an
# older clone of main it floats on main.
sync_src() {
  local dir="$1" tag="$2" url="$3"
  if [ -d "$dir/.git" ]; then
    git -C "$dir" fetch --depth 1 "$url" "refs/tags/$tag:refs/tags/$tag" &&
      git -C "$dir" checkout -q --detach "refs/tags/$tag"
  else
    git clone --branch "$tag" --depth 1 "$url" "$dir"
  fi
}

# Back up an existing zn to zn.bak before replacing it. A zn.bak that is a regular
# file is an earlier run's backup (of any older zn: every upgrade leaves one) and is
# replaced. A link or a directory of that name was never made here (cp would write
# through a link to its target): that stops the install, both left untouched.
backup_zn() {
  local dest="$ZINC_BIN_DIR/zn" bak="$ZINC_BIN_DIR/zn.bak"
  [ -e "$dest" ] || [ -L "$dest" ] || return 0
  if [ -L "$bak" ] || { [ -e "$bak" ] && [ ! -f "$bak" ]; }; then
    die "zn.bak is not a file this installer made (a link or a directory): leaving zn and zn.bak untouched; move $bak aside and re-run"
  fi
  cp -f "$dest" "$bak" || die "cannot back up existing $dest to zn.bak"
}

# Download the release binary for this machine and verify it against SHA256SUMS.
# Returns 1 when there is no usable release (fall back to source); a present
# binary with a bad or missing checksum stops the install (exit 1).
install_release() {
  local name="$1" tmp want
  if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
    echo "no sha256sum or shasum: building from source"; return 1
  fi
  tmp="$(mktemp -d)" || return 1
  if ! curl -fsSL "$ZINC_RELEASE_URL/$name" -o "$tmp/$name" ||
     ! curl -fsSL "$ZINC_RELEASE_URL/SHA256SUMS" -o "$tmp/SHA256SUMS"; then
    rm -rf "$tmp"; echo "no release binary at $ZINC_RELEASE_URL: building from source"; return 1
  fi
  want="$(grep -E "^[0-9a-f]{64}  $name\$" "$tmp/SHA256SUMS" | head -n1 | cut -d' ' -f1)"
  if [ -z "$want" ] || ! sha256_ok "$tmp/$name" "$want"; then
    rm -rf "$tmp"
    die "checksum of $name missing or wrong: not installing it"
  fi
  backup_zn
  install -m 755 "$tmp/$name" "$ZINC_BIN_DIR/zn" ||
    { rm -rf "$tmp"; die "cannot install $name to $ZINC_BIN_DIR/zn"; }
  rm -rf "$tmp"
  echo "Installed: $ZINC_BIN_DIR/zn (release, $name)"
}

# a prerelease of ZIG_MIN (0.17.0-dev...) is older than ZIG_MIN
zig_new_enough() {
  local v
  v="$("$1" version 2>/dev/null)" || return 1
  case "$v" in "$ZIG_MIN"-*) return 1 ;; esac
  [ "$(printf '%s\n' "$ZIG_MIN" "${v%%-*}" | sort -V | head -n1)" = "$ZIG_MIN" ]
}

# The chat UI needs bun; without it zn serves only a small built-in page.
build_ui() {
  if ! command -v bun >/dev/null 2>&1; then
    BUN_DIR="$DATA_DIR/toolchain/bun"
    if [ ! -x "$BUN_DIR/bun" ]; then
      case "$(uname -m)" in
        x86_64) BUN_ARCH=x64; BUN_SHA="$BUN_SHA_x64" ;;
        aarch64|arm64) BUN_ARCH=aarch64; BUN_SHA="$BUN_SHA_aarch64"
          [ "$OS" = "darwin" ] && BUN_SHA="$BUN_SHA_darwin_aarch64" ;;
        *) echo "no bun for $(uname -m): skipping the chat UI"; return 0 ;;
      esac
      (command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1) ||
        { echo "no sha256sum or shasum to check bun with: skipping the chat UI"; return 0; }
      echo "Downloading bun $BUN_VER to $DATA_DIR/toolchain (for the chat UI) ..."
      mkdir -p "$BUN_DIR"
      if ! curl -fsSL "https://github.com/oven-sh/bun/releases/download/bun-v${BUN_VER}/bun-${OS}-${BUN_ARCH}.zip" -o "$BUN_DIR/bun.zip"; then
        echo "could not download bun: skipping the chat UI"; return 0
      fi
      # SHASUMS256.txt lists each bun-<os>-<arch>.zip with the same two-space format
      local bun_want
      bun_want="$(echo "$BUN_SHA" | cut -d' ' -f1)"
      if ! sha256_ok "$BUN_DIR/bun.zip" "$bun_want"; then
        rm -f "$BUN_DIR/bun.zip"; echo "bun's checksum does not match: skipping the chat UI"; return 0
      fi
      if command -v unzip >/dev/null 2>&1; then unzip -qjo "$BUN_DIR/bun.zip" -d "$BUN_DIR"
      else python3 -c 'import sys,zipfile,os;z=zipfile.ZipFile(sys.argv[1]);[open(os.path.join(sys.argv[2],os.path.basename(n)),"wb").write(z.read(n)) for n in z.namelist() if not n.endswith("/")]' "$BUN_DIR/bun.zip" "$BUN_DIR"; fi
      rm -f "$BUN_DIR/bun.zip"; chmod +x "$BUN_DIR/bun"
    fi
    PATH="$BUN_DIR:$PATH"
  fi
  step "Building the chat UI with bun"
  "$1/scripts/get-ui.sh" "$1/build/ui" || echo "the chat UI did not build: zn will serve its small built-in page"
}

build_source() {
  step "Checking Zig $ZIG_VER toolchain (bundles Zig + C23 Clang + ASM + linker)"
  ZIG_BIN="$(command -v zig || true)"
  if [ -n "$ZIG_BIN" ] && ! zig_new_enough "$ZIG_BIN"; then
    echo "$ZIG_BIN is older than Zig $ZIG_MIN; using a local $ZIG_VER instead."
    ZIG_BIN=""
  fi
  if [ -z "$ZIG_BIN" ]; then
    ZIG_OS="$OS"; [ "$OS" = "darwin" ] && ZIG_OS="macos" # ziglang.org spells it macos
    ZIG_DIR="$DATA_DIR/toolchain/zig-${ZIG_ARCH}-${ZIG_OS}-${ZIG_VER}"
    if [ ! -x "$ZIG_DIR/zig" ]; then
      ZIG_TAR="$DATA_DIR/toolchain/zig-${ZIG_ARCH}-${ZIG_OS}-${ZIG_VER}.tar.xz"
      ZIG_URL="https://ziglang.org/download/${ZIG_VER}/zig-${ZIG_ARCH}-${ZIG_OS}-${ZIG_VER}.tar.xz"
      echo "Downloading Zig $ZIG_VER to $DATA_DIR/toolchain ..."
      # GNU tar needs xz for -J; macOS tar (bsdtar) unpacks .tar.xz by itself
      [ "$OS" = "darwin" ] || command -v xz >/dev/null 2>&1 ||
        die "xz is required to unpack Zig but is not installed; install xz (and git) and re-run, or use a released binary"
      curl -fsSL "$ZIG_URL" -o "$ZIG_TAR" || die "cannot download Zig from $ZIG_URL"
      # Fail closed: no checksum tool, no index entry, or a mismatch all abort.
      if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
        die "no sha256sum or shasum to check the Zig download with: not using it"
      fi
      EXPECTED_SHA="$(curl -fsSL https://ziglang.org/download/index.json | grep -A3 "zig-${ZIG_ARCH}-${ZIG_OS}-${ZIG_VER}.tar.xz" | grep '"shasum"' | head -n1 | cut -d'"' -f4 || true)"
      if [ -z "$EXPECTED_SHA" ]; then die "no checksum for Zig $ZIG_VER in the download index: not using it"; fi
      sha256_ok "$ZIG_TAR" "$EXPECTED_SHA" || die "the Zig download's checksum is wrong: not using it"
      tar -xJf "$ZIG_TAR" -C "$DATA_DIR/toolchain" || die "cannot unpack the Zig download"
      rm -f "$ZIG_TAR"
    fi
    ZIG_BIN="$ZIG_DIR/zig"
  fi
  echo "Using: $("$ZIG_BIN" version) ($ZIG_BIN)"

  step "Building zn with -Dcpu=native --release=fast"
  SRC_DIR="$(pwd)"
  command -v git >/dev/null 2>&1 || die "git is required to build from source but is not found; install git and re-run, or use a released binary"
  if ! is_zinc_checkout "$SRC_DIR"; then
    SRC_DIR="$DATA_DIR/src"
    resolve_release_tag ||
      die "no release tag to clone (set ZINC_RELEASE_TAG or ZINC_RELEASE_URL to a tagged release)"
    echo "Fetching Zinc $RELEASE_TAG (the release this install fell back from) ..."
    sync_src "$SRC_DIR" "$RELEASE_TAG" https://github.com/bybrooklyn/Zinc.git ||
      die "cannot fetch Zinc $RELEASE_TAG into $SRC_DIR (git is required for a source build)"
  fi
  build_ui "$SRC_DIR"
  (cd "$SRC_DIR" && "$ZIG_BIN" build -Dcpu=native --release=fast) ||
    die "the source build failed"
  backup_zn
  install -m 755 "$SRC_DIR/zig-out/bin/zn" "$ZINC_BIN_DIR/zn" ||
    die "cannot install the built zn to $ZINC_BIN_DIR/zn"
  echo "Installed: $ZINC_BIN_DIR/zn (built for this CPU)"
}

step "1/3 Installing zn"
# a source checkout builds itself; elsewhere the release binary comes first
if [ -z "${ZINC_FROM_SOURCE:-}" ] && ! is_zinc_checkout "$(pwd)" && NAME="$(release_name)"; then
  install_release "$NAME" || build_source
else
  build_source
fi
# the command was `zinc` (and `q4z` before it): drop the old q4z, keep `zinc` as a link for this release
rm -f "$ZINC_BIN_DIR/q4z"
if [ -L "$ZINC_BIN_DIR/zinc" ]; then
  if [ "$(readlink "$ZINC_BIN_DIR/zinc" 2>/dev/null || true)" = "zn" ]; then
    ln -sfn zn "$ZINC_BIN_DIR/zinc" || echo "warning: cannot link $ZINC_BIN_DIR/zinc -> zn" >&2
    echo "Linked: $ZINC_BIN_DIR/zinc -> zn (the old name; it goes away next release)"
  else
    echo "zinc exists and is not our symlink to zn: leaving it alone" >&2
  fi
elif [ -e "$ZINC_BIN_DIR/zinc" ]; then
  echo "zinc exists and is not our symlink to zn: leaving it alone" >&2
else
  ln -sfn zn "$ZINC_BIN_DIR/zinc" ||
    echo "warning: cannot link $ZINC_BIN_DIR/zinc -> zn" >&2
  echo "Linked: $ZINC_BIN_DIR/zinc -> zn (the old name; it goes away next release)"
fi

step "2/3 Checking this machine (zn doctor)"
"$ZINC_BIN_DIR/zn" doctor || true

if [ -n "${ZINC_SKIP_SETUP:-}" ]; then
  bold "Zinc install complete. (setup skipped: ZINC_SKIP_SETUP=1; run \`zn setup\` when ready)"
  exit 0
fi

step "3/3 Setup: model (package or checkpoint), devices, context (zn setup)"
# the setup reads answers from the terminal, so it works under `curl ... | bash` too
if [ -r /dev/tty ] && [ -w /dev/tty ]; then
  "$ZINC_BIN_DIR/zn" setup </dev/tty || true
else
  cat <<EOF

No terminal to ask questions on; run the setup later with:  zn setup   (or zn setup --yes)
It downloads the signed model package via \`zn pull\` (~29-39 GB on first setup; see
\`zn pull --help\`), or $MODEL_REPO (~104 GiB) plus the experts build, picks devices
and context and runs a smoke test. Then:  zn chat   or   zn serve   (zn service install keeps it running)

EOF
fi

if ! command -v zn >/dev/null 2>&1; then
  echo "Tip: add ~/.local/bin to your PATH:"
  echo '  export PATH="$HOME/.local/bin:$PATH"'
fi
bold "Zinc install complete."
