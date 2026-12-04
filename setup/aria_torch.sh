#!/usr/bin/env bash
exec > /root/aria2.log 2>&1
set -x
cd /root
rm -f torch_cu128.whl torch_cu128.whl.aria2
aria2c -x 8 -s 8 -k 4M --max-tries=30 --retry-wait=2 --summary-interval=15 \
  --user-agent='curl/8.5.0' \
  -o torch_cu128.whl \
  'https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.10.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl'
RC=$?
ls -la torch_cu128.whl
echo ARIA_RC=$RC
