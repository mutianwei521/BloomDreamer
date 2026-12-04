#!/usr/bin/env bash
# Copies the lake models and the world files of this release into the source
# tree of VRX and completes the wave model with the mesh and the shaders that
# it shares with the VRX model coast_waves (those files belong to VRX and are
# not redistributed in this release).
#
# New files only need "colcon build --symlink-install" once; nothing in VRX is
# modified by this script.
#
# usage:     install_madine_models.sh <vrx_gz source directory> <gazebo directory of this release>
# example:   install_madine_models.sh ~/usv_ws/src/vrx/vrx_gz BloomDreamer_code/gazebo
set -euo pipefail

VRX_GZ="${1:?usage: install_madine_models.sh <vrx_gz source directory> <gazebo directory of this release>}"
GZ="${2:?usage: install_madine_models.sh <vrx_gz source directory> <gazebo directory of this release>}"
COAST="$VRX_GZ/models/coast_waves"
WAVES="$VRX_GZ/models/madine_waves"

[ -d "$VRX_GZ/worlds" ] && [ -d "$VRX_GZ/models" ] || { echo "not a vrx_gz source directory: $VRX_GZ" >&2; exit 1; }
[ -d "$GZ/models/madine_terrain" ] && [ -d "$GZ/models/madine_waves" ] && [ -d "$GZ/worlds" ] || {
    echo "not the gazebo directory of this release: $GZ" >&2; exit 1; }
[ -d "$COAST/materials" ] && [ -d "$COAST/meshes" ] && [ -f "$COAST/model.config" ] || {
    echo "coast_waves model not found under $VRX_GZ/models" >&2; exit 1; }

mkdir -p "$VRX_GZ/models/madine_terrain" "$WAVES" "$VRX_GZ/worlds"
cp -r "$GZ/models/madine_terrain/." "$VRX_GZ/models/madine_terrain/"
cp "$GZ/models/madine_waves/model.sdf" "$WAVES/model.sdf"
cp -r "$COAST/materials" "$COAST/meshes" "$WAVES/"
cp "$COAST/model.config" "$WAVES/model.config"
cp "$GZ/worlds/madine.sdf" "$GZ/worlds/madine_train.sdf" "$VRX_GZ/worlds/"

echo "installed in $VRX_GZ:"
echo "  models/madine_terrain  ($(ls "$VRX_GZ/models/madine_terrain" | tr '\n' ' '))"
echo "  models/madine_waves    ($(ls "$WAVES" | tr '\n' ' '))"
echo "  worlds/madine.sdf, worlds/madine_train.sdf"
echo "The spawn pose is gazebo/config/madine_spawn.yaml of this release."
