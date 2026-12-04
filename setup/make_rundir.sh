#!/usr/bin/env bash
# Builds the flat run directory that the launch scripts of this release expect.
# The Python programs were all started from one directory (the scripts change
# into it and call "python3 log_episodes.py ..."), because the drivers import
# the world-model modules as plain modules of the same folder.
#
# usage:     make_rundir.sh <root of this release> <run directory>
# example:   make_rundir.sh BloomDreamer_code ~/dual_rssm_data
#
# Afterwards adapt the paths in the launch scripts (DOCUMENTATION.md Section 7):
#   /root/dual_rssm_data            -> the run directory made here
#   /root/usv_ws                    -> the ROS 2 workspace
#   /mnt/d/USV具身20261013/bloom_env_out/server -> folder of the policy checkpoints
set -euo pipefail

REL="${1:?usage: make_rundir.sh <root of this release> <run directory>}"
DST="${2:?usage: make_rundir.sh <root of this release> <run directory>}"

[ -d "$REL/ros2_ws/src/dual_rssm" ] && [ -d "$REL/evaluation" ] || {
    echo "not the root of this release: $REL" >&2; exit 1; }

mkdir -p "$DST/server"
# shellcheck disable=SC2086
cp "$REL"/ros2_ws/src/dual_rssm/*.py \
   "$REL"/evaluation/*.py \
   "$REL"/analysis/*.py \
   "$REL"/analysis/diagnostics/*.py \
   "$REL"/rendering/*.py \
   "$REL"/training/*.py \
   "$REL"/ros2_ws/src/bloom_env/bloom_env/collect_*.py \
   "$DST/"
echo "run directory ready: $DST"
echo "  $(find "$DST" -maxdepth 1 -name '*.py' | wc -l) Python programs"
echo "  put the world-model checkpoints into $DST/server/ and the policy checkpoints"
echo "  into the folder the launch scripts name, then adapt the paths of the scripts"
