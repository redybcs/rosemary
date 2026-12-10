# WPE WebKit, which nixpkgs does not have yet (NixOS/nixpkgs#449108): its WebKitGTK, with the
# WPE port's sources and options in place of GTK's. Compiling it takes an hour or more.
{ lib
, fetchurl
, webkitgtk_6_0
, fontconfig
, glib
, libdrm
, libinput
, libjpeg
, libpng
, libsoup_3
, zlib
, wayland-protocols
, wayland-scanner
}:

webkitgtk_6_0.overrideAttrs (old: rec {
  pname = "wpewebkit";
  version = "2.54.4";
  name = "${pname}-${version}";

  src = fetchurl {
    url = "https://wpewebkit.org/releases/${name}.tar.xz";
    hash = "sha256-HCbwmZM2ZsFKh0JJB6Z7DLCCY+jqfHBlr2RIF8BQUfc=";
  };

  # The one that lets the web process' sandbox see the Nix store; the others are not for this port.
  patches = lib.filter (patch: lib.hasInfix "bubblewrap" (toString patch)) old.patches;

  outputs = [ "out" "dev" ];
  separateDebugInfo = false;
  postFixup = "";

  nativeBuildInputs = old.nativeBuildInputs ++ [ wayland-scanner ];
  # What came with GTK, and what only this port uses.
  buildInputs = old.buildInputs ++ [ fontconfig libdrm libinput libjpeg libpng wayland-protocols zlib ];
  propagatedBuildInputs = [ glib libsoup_3 ];

  cmakeFlags = lib.filter (flag: lib.hasInfix "_EXECUTABLE=" flag) old.cmakeFlags ++ [
    "-DPORT=WPE"
    "-DENABLE_DOCUMENTATION=OFF"
    "-DENABLE_GAMEPAD=OFF"
    "-DENABLE_INTROSPECTION=OFF"
    "-DENABLE_MINIBROWSER=OFF"
    "-DENABLE_SPEECH_SYNTHESIS=OFF"
    "-DENABLE_WEBDRIVER=OFF"
    "-DENABLE_WPE_LEGACY_API=OFF"
    "-DENABLE_WPE_PLATFORM_DRM=OFF"
    "-DENABLE_WPE_PLATFORM_HEADLESS=OFF"
    "-DENABLE_WPE_QT_API=OFF"
    "-DUSE_FLITE=OFF"
    "-DUSE_LIBBACKTRACE=OFF"
    "-DUSE_SYSPROF_CAPTURE=OFF"
  ];

  passthru = { };
  meta = {
    description = "Web content rendering engine, WPE port";
    homepage = "https://wpewebkit.org";
    license = lib.licenses.bsd2;
    platforms = lib.platforms.linux;
  };
})
