#Requires -Version 5.1
# Zinc installer for Windows (x86_64): the release zn.exe for this CPU (checksum verified, chat
# UI built in), or a source build with a local Zig; then `zn doctor` and `zn setup`.
#   irm https://raw.githubusercontent.com/bybrooklyn/Zinc/main/install.ps1 | iex
#   $env:ZINC_FROM_SOURCE=1   always build from source
#   $env:ZINC_RELEASE_URL     where the binaries and SHA256SUMS are (default: latest release)
#   $env:ZINC_BIN_DIR         where zn.exe goes (default: %LOCALAPPDATA%\zinc\bin, put on PATH)
#   $env:ZINC_SKIP_SETUP=1    install zn, run `zn doctor`, do not run `zn setup`
# The data directory is %LOCALAPPDATA%\zinc (models, config, conversations).
# No admin rights are used; only the user's own PATH is changed.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue" # Invoke-WebRequest is slow with a progress bar
# GitHub needs TLS 1.2, which Windows PowerShell 5.1 does not always enable by itself
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

$DataDir = Join-Path $env:LOCALAPPDATA "zinc"
$BinDir = if ($env:ZINC_BIN_DIR) { $env:ZINC_BIN_DIR } else { Join-Path $DataDir "bin" }
$ReleaseUrl = if ($env:ZINC_RELEASE_URL) { $env:ZINC_RELEASE_URL } else { "https://github.com/bybrooklyn/Zinc/releases/latest/download" }
$ZigVer = "0.17.1"
$ModelRepo = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
$Zn = Join-Path $BinDir "zn.exe"

function Step($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }

# Trust a checkout here only if its build.zig.zon says .name = .zinc; any other
# build.zig (another project) is not built, the release tag is cloned instead.
function Test-ZincCheckout($dir) {
    $zon = Join-Path $dir "build.zig.zon"
    return (Test-Path (Join-Path $dir "build.zig")) -and (Test-Path $zon) -and
        ((Get-Content $zon -Raw) -match '(?m)^\s*\.name\s*=\s*\.zinc(\s|,|$)')
}

# The tag the source fallback clones: $env:ZINC_RELEASE_TAG, else a tagged
# $env:ZINC_RELEASE_URL, else the latest release's tag. Never floating main.
function Get-ReleaseTag {
    if ($env:ZINC_RELEASE_TAG) { return $env:ZINC_RELEASE_TAG }
    if ($ReleaseUrl -match '/releases/download/(v[^/]+)') { return $Matches[1] }
    try {
        $r = Invoke-RestMethod -UseBasicParsing -Uri "https://api.github.com/repos/bybrooklyn/Zinc/releases/latest"
        if ($r.tag_name) { return $r.tag_name }
    } catch {}
    return $null
}

# Back up an existing zn.exe to zn.exe.bak, once a run (the avx512 install after v3
# keeps the first backup). A .bak that is a regular file is an earlier run's backup (of
# any older zn.exe: every upgrade leaves one) and is replaced; a link or a folder of that
# name was never made here: stop, both left untouched.
$ZnRun = @{ BackedUp = $false }
function Backup-Zn {
    if ($ZnRun.BackedUp) { return }
    $ZnRun.BackedUp = $true
    if (-not (Test-Path $Zn)) { return }
    $bak = "$Zn.bak"
    if (Test-Path $bak) {
        $item = Get-Item -Force $bak
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "zn: zn.exe.bak is not a file this installer made (a link or a folder): leaving zn.exe and zn.exe.bak untouched; move it aside and re-run"
        }
    }
    Copy-Item $Zn $bak -Force
}

# The Zinc checkout in $dir at release tag $tag: a fresh tag clone, or the tag fetched
# into an existing clone and checked out. Never `git pull`: in an earlier run's tag
# clone it re-fetches that same tag (an upgrade rebuilt the old release), and in an
# older clone of main it floats on main.
function Sync-Src($dir, $tag, $url) {
    if (Test-Path (Join-Path $dir ".git")) {
        git -C $dir fetch --depth 1 $url "refs/tags/${tag}:refs/tags/$tag"
        if ($LASTEXITCODE -eq 0) { git -C $dir checkout -q --detach "refs/tags/$tag" }
    } else {
        git clone --branch $tag --depth 1 $url $dir
    }
    if ($LASTEXITCODE -ne 0) { throw "zn: cannot fetch Zinc $tag into $dir (git is required for a source build)" }
}

if ([Environment]::Is64BitOperatingSystem -eq $false -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    throw "zn: Windows builds are x86_64 only"
}
New-Item -ItemType Directory -Force -Path $BinDir, (Join-Path $DataDir "toolchain"), (Join-Path $DataDir "models") | Out-Null

# Download zn-x86_64-windows-$variant.exe, check it against SHA256SUMS, install it as zn.exe.
# $false: no release to use (fall back to source); a wrong or missing checksum stops the install.
function Install-Release($variant) {
    $name = "zn-x86_64-windows-$variant.exe"
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("zinc-" + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "$ReleaseUrl/$name" -OutFile (Join-Path $tmp $name)
            Invoke-WebRequest -UseBasicParsing -Uri "$ReleaseUrl/SHA256SUMS" -OutFile (Join-Path $tmp "SHA256SUMS")
        } catch {
            Write-Host "no release binary at ${ReleaseUrl}: building from source"
            return $false
        }
        $line = Get-Content (Join-Path $tmp "SHA256SUMS") | Where-Object { $_ -match "^([0-9a-f]{64})  $([regex]::Escape($name))$" } | Select-Object -First 1
        if (-not $line) { throw "zn: no checksum for $name in SHA256SUMS: not installing it" }
        $want = $line.Substring(0, 64)
        $got = (Get-FileHash -Algorithm SHA256 (Join-Path $tmp $name)).Hash.ToLower()
        if ($got -ne $want) { throw "zn: checksum of $name is wrong: not installing it" }
        # back up an existing zn.exe before replacing it (idempotent re-runs keep zn.bak)
        Backup-Zn
        Copy-Item (Join-Path $tmp $name) $Zn -Force
        Write-Host "Installed: $Zn (release, $variant)"
        return $true
    } finally {
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    }
}

# The v3 build (AVX2) runs on any recent x86_64; its preflight says if the AVX-512 one would.
function Wants-Avx512 {
    $ErrorActionPreference = "Continue" # PowerShell 5.1 turns redirected stderr into errors
    $out = & $Zn preflight --no-bench 2>&1 | Out-String
    if ($LASTEXITCODE -eq -1073741795) { throw "zn: this CPU lacks AVX2 (illegal instruction): build from source with ZINC_FROM_SOURCE=1" }
    return $out -match "F:1 BW:1 VNNI:1 GFNI:1"
}

function Build-Source {
    Step "Checking Zig $ZigVer (bundles Zig, Clang and the linker)"
    $zig = Get-Command zig -ErrorAction SilentlyContinue
    if ($zig -and (& $zig.Source version) -eq $ZigVer) {
        $ZigBin = $zig.Source
    } else {
        $ZigDir = Join-Path $DataDir "toolchain\zig-x86_64-windows-$ZigVer"
        $ZigBin = Join-Path $ZigDir "zig.exe"
        if (-not (Test-Path $ZigBin)) {
            $zip = Join-Path $DataDir "toolchain\zig.zip"
            $file = "zig-x86_64-windows-$ZigVer.zip"
            Write-Host "Downloading Zig $ZigVer ..."
            Invoke-WebRequest -UseBasicParsing -Uri "https://ziglang.org/download/$ZigVer/$file" -OutFile $zip
            $index = Invoke-RestMethod -UseBasicParsing -Uri "https://ziglang.org/download/index.json"
            $sum = $index.$ZigVer.'x86_64-windows'.shasum
            if (-not $sum) { throw "zn: no checksum for Zig $ZigVer in the download index: not using it" }
            if ((Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower() -ne $sum) { throw "zn: the Zig download's checksum is wrong: not using it" }
            Expand-Archive -Path $zip -DestinationPath (Join-Path $DataDir "toolchain") -Force
            Remove-Item $zip -Force
        }
    }
    Write-Host "Using: $(& $ZigBin version) ($ZigBin)"

    Step "Building zn.exe with -Dcpu=native --release=fast"
    $src = Get-Location
    if (-not (Test-ZincCheckout $src)) {
        $src = Join-Path $DataDir "src"
        $tag = Get-ReleaseTag
        if (-not $tag) { throw "zn: no release tag to clone (set ZINC_RELEASE_TAG or ZINC_RELEASE_URL to a tagged release)" }
        Write-Host "Fetching Zinc $tag (the release this install fell back from) ..."
        Sync-Src $src $tag "https://github.com/bybrooklyn/Zinc.git"
    }
    # the chat UI needs bun and bash (scripts/get-ui.sh); without them zn serves a small page
    if ((Get-Command bun -ErrorAction SilentlyContinue) -and (Get-Command bash -ErrorAction SilentlyContinue)) {
        Push-Location $src; bash scripts/get-ui.sh build/ui; Pop-Location
    } else { Write-Host "no bun or bash: zn will serve its small built-in page instead of the chat UI" }
    Push-Location $src
    & $ZigBin build -Dcpu=native --release=fast
    $rc = $LASTEXITCODE
    Pop-Location
    if ($rc -ne 0) { throw "zn: the build failed" }
    Backup-Zn
    Copy-Item (Join-Path $src "zig-out\bin\zn.exe") $Zn -Force
    Write-Host "Installed: $Zn (built for this CPU)"
}

Step "1/3 Installing zn"
if (-not $env:ZINC_FROM_SOURCE -and -not (Test-ZincCheckout (Get-Location)) -and (Install-Release "v3")) {
    if (Wants-Avx512) { $null = Install-Release "avx512" }
} else {
    Build-Source
}

# zn on the user's PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (($userPath -split ";") -notcontains $BinDir) {
    [Environment]::SetEnvironmentVariable("Path", ($(if ($userPath) { "$userPath;" } else { "" }) + $BinDir), "User")
    $env:Path = "$env:Path;$BinDir"
    Write-Host "Added $BinDir to your PATH (new terminals see it)"
}

Step "2/3 Checking this machine (zn doctor)"
& $Zn doctor

if ($env:ZINC_SKIP_SETUP) {
    Write-Host "`nZinc install complete. (setup skipped: ZINC_SKIP_SETUP=1; run `zn setup` when ready)" -ForegroundColor Green
    return
}

Step "3/3 Setup: model, experts, MTP head, devices, context (zn setup)"
if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
    & $Zn setup
} else {
    Write-Host @"

No console to ask questions on; run the setup later with:  zn setup   (or zn setup --yes)
It downloads the signed model package via `zn pull` (~29-39 GB on first setup; see
`zn pull --help`), or $ModelRepo (~104 GiB) plus the experts build, picks devices
and context and runs a smoke test.
Then:  zn chat   or   zn serve
"@
}
Write-Host "`nZinc install complete." -ForegroundColor Green
