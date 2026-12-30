#!/usr/bin/env bash
# Build on a Linux checkout. No root privileges or package maintainer scripts.
set -euo pipefail
export LC_ALL=C
umask 022
cd "$(dirname "$0")/.."
version=$(<VERSION)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid VERSION" >&2; exit 1; }
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}
[[ $SOURCE_DATE_EPOCH =~ ^[0-9]+$ ]] || { echo "Set SOURCE_DATE_EPOCH outside Git" >&2; exit 1; }
out=${1:-dist}
name="drok-mujoco_${version}_amd64.deb"
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
base="$tmp/root"
app="$base/usr/share/drok-mujoco"
mkdir -p "$base/DEBIAN" "$app"/{src,models/meshes,models/terrain}
install -m644 VERSION requirements.lock "$app/"
install -m644 models/{darm.urdf,drok.urdf,scene.xml} "$app/models/"
install -m644 models/meshes/*.{STL,stl} "$app/models/meshes/"
install -m644 models/terrain/*.{xml,msh,png,npz,npy,bin} "$app/models/terrain/"
install -m644 src/{arm_control,bridge,check_field,check_terrain,desktop,field,joystick,light_model,motors,native,orbit_view,projection,simulation,station,terrain,web_scene}.py "$app/src/"
install -m644 src/{drok.svg,joystick.html,joystick.css,joystick.js} "$app/src/"
install -Dm755 packaging/drok-mujoco "$base/usr/bin/drok-mujoco"
install -Dm644 packaging/drok-mujoco.desktop "$base/usr/share/applications/drok-mujoco.desktop"
install -Dm644 src/drok.svg "$base/usr/share/icons/hicolor/scalable/apps/drok-mujoco.svg"
install -Dm644 packaging/copyright "$base/usr/share/doc/drok-mujoco/copyright"
if command -v desktop-file-validate >/dev/null; then
    desktop-file-validate packaging/drok-mujoco.desktop
fi
(
    cd "$base"
    find usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums
)
cat > "$base/DEBIAN/control" <<EOF
Package: drok-mujoco
Version: $version
Section: science
Priority: optional
Architecture: amd64
Maintainer: kanghyunmin-bot <225317165+kanghyunmin-bot@users.noreply.github.com>
Homepage: https://github.com/kanghyunmin-bot/drok-mujoco
Installed-Size: $(du -sk --apparent-size "$base/usr" | cut -f1)
Depends: python3 (>= 3.12), python3 (<< 3.15), python3-venv, ca-certificates, libgl1, libegl1, libgl1-mesa-dri, libx11-6, libxrandr2, libxcursor1, libxi6, libxinerama1, libxxf86vm1
Suggests: x-www-browser, fonts-noto-cjk
Description: DRoK tracked robot simulator with MuJoCo and local joystick controls
 Explore four terrain courses, drive the tracked base and move the arm
 by dragging its gripper. A desktop session is needed for visualization.
 The first launch downloads hash-checked Python wheels into a per-user
 virtual environment. No physical robot interfaces are included.
EOF
find "$base" -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +
dpkg-deb --root-owner-group --threads-max=1 -Zxz -z6 --build "$base" "$out/$name"
(cd "$out" && sha256sum "$name" > SHA256SUMS && sha256sum -c SHA256SUMS)
