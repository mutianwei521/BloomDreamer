#!/usr/bin/env bash
# Switch Ubuntu archive + ROS 2 apt sources to Aliyun domestic mirrors.
set -e
pkill -9 apt-get 2>/dev/null || true
pkill -9 -f 'apt/methods' 2>/dev/null || true
sleep 1

# Ubuntu noble (deb822 format)
cat > /etc/apt/sources.list.d/ubuntu.sources <<'EOF'
Types: deb
URIs: https://mirrors.aliyun.com/ubuntu/
Suites: noble noble-updates noble-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: https://mirrors.aliyun.com/ubuntu/
Suites: noble-security
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF

# ROS 2 (new per-OS-suite layout)
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] https://mirrors.aliyun.com/ros2/ubuntu noble main" \
  > /etc/apt/sources.list.d/ros2.list

apt-get update 2>&1 | grep -E '^(Get|Hit|Err|E:)' | head -10
echo "=== verify ==="
apt-cache policy ros-jazzy-desktop | grep -m1 Candidate
