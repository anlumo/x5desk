#!/bin/bash
# The Linux release build, run as root in a debian:12 container with the checkout at /src (release.yml; README, "Build
# from source", has the same command for a local run). Debian 12 has glibc 2.36, so the binary runs where glibc is
# 2.36 or newer. Its PipeWire, 0.3.65, is too old: the PipeWire camera calls `pw_stream_return_buffer`, which libraries
# before 1.2 lack, so the build links bookworm-backports' 1.4. The archive's binary takes the host's library and needs
# PipeWire 1.2 or newer there; the AppImage carries 1.4's client library with the plugins, modules and client.conf a
# client loads (AppRun points it at them), so it also runs where the host's is older (Ubuntu 24.04's 1.0).
# In: $RUST (toolchain), $DIR (the archive's name), $IMG (the AppImage's), $CARGO_HOME; out: /src/$DIR.tar.gz,
# /src/$IMG and their .sha256.
set -euo pipefail
cd /src
export DEBIAN_FRONTEND=noninteractive
echo "deb http://deb.debian.org/debian bookworm-backports main" > /etc/apt/sources.list.d/backports.list
apt-get update -q
apt-get install -y -q --no-install-recommends ca-certificates curl python3 squashfs-tools \
  build-essential pkg-config clang libclang-dev libasound2-dev libdbus-1-dev
apt-get install -y -q --no-install-recommends -t bookworm-backports libpipewire-0.3-dev libpipewire-0.3-modules \
  pipewire-bin
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST"
export PATH="$CARGO_HOME/bin:$PATH"

cargo build --release --locked -p app
bin=${CARGO_TARGET_DIR:-target}/release/x5desk
if ldd "$bin" | grep "not found"; then exit 1; fi
"$bin" mcp --help > /tmp/usage.txt
grep -q "usage: x5desk mcp" /tmp/usage.txt
ls -l "$bin"

# The licence texts of the bundled models and fonts and of every crate the binary links, as each crate ships them;
# INDEX.txt lists them all with licence and source, also those whose package holds no licence file.
rm -rf "$DIR"
mkdir -p "$DIR/licenses/models" "$DIR/licenses/fonts" "$DIR/licenses/crates"
cp "$bin" README.md LICENSE packaging/x5desk.desktop packaging/70-x5desk.rules crates/app/icon/x5desk.png "$DIR/"
cp crates/*/models/LICENSE-* crates/media/src/aacenc/NOTICE-vo-aacenc "$DIR/licenses/models/"
cp crates/app/fonts/LICENSE-* "$DIR/licenses/fonts/"
python3 - "$DIR/licenses/crates" <<'EOF'
import json, pathlib, shutil, subprocess, sys

out = pathlib.Path(sys.argv[1])
m = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", "x86_64-unknown-linux-gnu"]))
pk = {p["id"]: p for p in m["packages"]}
deps = {n["id"]: n["deps"] for n in m["resolve"]["nodes"]}
seen, todo = set(), [next(p["id"] for p in m["packages"] if p["name"] == "app" and p["source"] is None)]
while todo:
    i = todo.pop()
    if i not in seen:
        seen.add(i)
        todo += [d["pkg"] for d in deps[i] if any(k["kind"] != "dev" for k in d["dep_kinds"])]
rows = []
for p in sorted((pk[i] for i in seen if pk[i]["source"]), key=lambda p: (p["name"], p["version"])):
    fs = [f for f in pathlib.Path(p["manifest_path"]).parent.iterdir() if f.is_file()
          and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE", "UNLICENSE"))]
    if fs:
        d = out / f'{p["name"]}-{p["version"]}'
        d.mkdir(parents=True)
        for f in fs:
            shutil.copy(f, d / f.name)
    rows.append(f'{p["name"]} {p["version"]} | {p["license"] or "see its files"} | {p["repository"] or ""} | {len(fs)} file(s)')
(out / "INDEX.txt").write_text("\n".join(rows) + "\n")
EOF
tar -czf "$DIR.tar.gz" "$DIR"
sha256sum "$DIR.tar.gz" | tee "$DIR.tar.gz.sha256"
ls -l "$DIR.tar.gz"

# The AppImage: the AppImage project's runtime, which mounts the squashfs appended to it (or unpacks it, with
# --appimage-extract-and-run) and starts its AppRun, before a squashfs of the AppDir
rt=${CARGO_TARGET_DIR:-target}/appimage-runtime-20251108
[[ -f $rt ]] || curl --proto '=https' --tlsv1.2 -fsSL -o "$rt" \
  https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
echo "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d  $rt" | sha256sum -c
a=$IMG.AppDir l=/usr/lib/x86_64-linux-gnu
rm -rf "$a"
mkdir -p "$a/usr/bin" "$a/usr/lib/spa-0.2" "$a/usr/lib/pipewire-0.3" "$a/usr/share/pipewire" \
  "$a/usr/share/icons/hicolor/256x256/apps"
cp -r packaging/AppRun "$DIR"/{x5desk.desktop,x5desk.png,README.md,LICENSE,licenses} "$a/"
ln -s x5desk.png "$a/.DirIcon"
cp "$bin" "$a/usr/bin/"
cp crates/app/icon/x5desk.png "$a/usr/share/icons/hicolor/256x256/apps/"
# libselinux too: Debian's protocol-native module links it, and some systems (Arch) have none
cp $l/libpipewire-0.3.so.0 $l/libselinux.so.1 "$a/usr/lib/"
cp -r $l/spa-0.2/{support,audioconvert,videoconvert} "$a/usr/lib/spa-0.2/"
cp $l/pipewire-0.3/libpipewire-module-{rt,protocol-native,client-{node,device},adapter,metadata,session-manager}.so \
  "$a/usr/lib/pipewire-0.3/"
cp /usr/share/pipewire/client.conf "$a/usr/share/pipewire/"
mkdir "$a/licenses/appimage-runtime" "$a/licenses/pipewire" "$a/licenses/libselinux"
cp packaging/LICENSE-appimage-runtime "$a/licenses/appimage-runtime/LICENSE"
cp /usr/share/doc/libpipewire-0.3-0/copyright "$a/licenses/pipewire/"
cp /usr/share/doc/libselinux1/copyright "$a/licenses/libselinux/"
cp /usr/share/common-licenses/LGPL-2.1 "$a/licenses/"
mksquashfs "$a" "$a.squashfs" -root-owned -noappend -comp zstd -quiet
cat "$rt" "$a.squashfs" > "$IMG"
rm "$a.squashfs"
chmod +x "$IMG"
APPIMAGE_EXTRACT_AND_RUN=1 "./$IMG" mcp --help > /tmp/usage.txt
grep -q "usage: x5desk mcp" /tmp/usage.txt
sha256sum "$IMG" | tee "$IMG.sha256"
ls -l "$IMG"
