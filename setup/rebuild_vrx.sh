#!/usr/bin/env bash
# Isolate WSL from Windows PATH (Anaconda pollution), then rebuild VRX cleanly.
set -e
# 1. stop appending the Windows PATH inside WSL
if ! grep -q '\[interop\]' /etc/wsl.conf 2>/dev/null; then
  printf '\n[interop]\nappendWindowsPath=false\n' >> /etc/wsl.conf
fi
cat /etc/wsl.conf
rm -rf /root/usv_ws/build /root/usv_ws/install /root/usv_ws/log
echo "REBUILD_PREP_DONE"
