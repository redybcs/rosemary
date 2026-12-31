#!/usr/bin/env bash
# Sets up ROSEMARY_DLSS5, experimental: NVIDIA's DLSS 5 under Wine, as NVIDIA has only a
# Windows library of it. Needs Nix, an RTX 50 GPU, driver 615 or newer, and any Proton in
# Steam, for its NVAPI. Then: ROSEMARY_DLSS5=<directory>, with ROSEMARY_DLSS.
#
# install.sh [directory], by default ~/.local/share/rosemary/dlss5
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
to=${1:-$HOME/.local/share/rosemary/dlss5}
# The library is in the release of NVIDIA's own RTX Remix, and is this very one.
release=https://github.com/NVIDIAGameWorks/rtx-remix/releases/download/remix-1.6.1/rtx-remix-for-x64-games-release-remix-1.6.1.zip
known=2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f
driver=/run/opengl-driver/lib/nvidia/wine

mkdir -p "$to"
is_known() { [ -f "$1" ] && echo "$known  $1" | sha256sum --check --status; }
if ! is_known "$to/nvngx_dlssnr.dll"; then
    zip=${REMIX_ZIP:-$to/remix.zip}
    [ -f "$zip" ] || curl --fail --location --output "$zip" "$release"
    nix shell nixpkgs#unzip -c unzip -o -j -q "$zip" nvngx_dlssnr.dll -d "$to"
    is_known "$to/nvngx_dlssnr.dll" || { rm -f "$to/nvngx_dlssnr.dll"; echo "not the file NVIDIA released" >&2; exit 1; }
    [ -n "${REMIX_ZIP:-}" ] || rm -f "$zip"
fi

proton_file() {
    find -L "$HOME/.local/share/Steam/compatibilitytools.d" "$HOME/.local/share/Steam/steamapps/common" \
        -path "*x86_64-windows/$1" -path "*$2*" -print -quit 2>/dev/null || true
}
nvapi=$(proton_file nvapi64.dll nvapi)
dxgi=$(proton_file dxgi.dll dxvk)
[ -n "$nvapi" ] && [ -n "$dxgi" ] || { echo "no Proton with NVAPI in Steam" >&2; exit 1; }

headers=$(nix build --no-link --print-out-paths nixpkgs#vulkan-headers)
nix shell nixpkgs#zig -c zig cc -target x86_64-windows-gnu -O2 -s -I"$headers/include" \
    "$here/helper.c" -o "$to/helper.exe"
# Kept from Nix's garbage collector by this link.
nix build nixpkgs#wineWow64Packages.stable --out-link "$to/wine"

cat > "$to/start" <<'START'
#!/usr/bin/env bash
# What Rosemary runs: start <file> <width> <height>.
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
export WINEPREFIX=$here/prefix WINEDEBUG=-all DXVK_ENABLE_NVAPI=1
export DXVK_LOG_LEVEL=none DXVK_NVAPI_LOG_LEVEL=none
export WINEDLLOVERRIDES="mscoree,mshtml=;winemenubuilder.exe,winedbg.exe=d;nvapi64,dxgi=n,b"
unset LD_PRELOAD LD_LIBRARY_PATH VK_INSTANCE_LAYERS NVPRESENT_ENABLE_SMOOTH_MOTION
exec "$here/wine/bin/wine" "$here/helper.exe" "Z:$1" "$2" "$3"
START
chmod +x "$to/start"

export WINEPREFIX=$to/prefix WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=;winemenubuilder.exe=d"
"$to/wine/bin/wineboot" -i >/dev/null 2>&1
system=$WINEPREFIX/drive_c/windows/system32
install -m 644 "$driver/nvngx.dll" "$driver/_nvngx.dll" "$nvapi" "$system/"
rm -f "$system/dxgi.dll"
install -m 644 "$dxgi" "$system/"
"$to/wine/bin/wine" reg add 'HKLM\SOFTWARE\NVIDIA Corporation\Global\NGXCore' \
    /v FullPath /t REG_SZ /d 'C:\windows\system32' /f >/dev/null
"$to/wine/bin/wineserver" -w
echo "ROSEMARY_DLSS5=$to"
