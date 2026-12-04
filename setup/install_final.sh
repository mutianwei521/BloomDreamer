#!/usr/bin/env bash
exec > /root/install_final.log 2>&1
set -x
pkill -f 'pip download' 2>/dev/null; sleep 2
cd /root/nvdeps
# delete the wrongly-versioned duplicates downloaded in round 2 (keep pinned)
ls *.whl | sort | awk -F- '{print}' > /tmp/allw.txt
rm -f nvidia_cusparse_cu12-12.5.10.65* nvidia_cublas_cu12-12.9.2.10* \
      nvidia_cuda_nvrtc_cu12-12.9.86* 2>/dev/null
# fetch ONLY the small missing pieces, pinned
for spec in 'cuda-bindings==12.9.4' 'cuda-pathfinder' 'MarkupSafe' 'mpmath'; do
  timeout 300 python3 -m pip download --no-deps -q \
    --index-url https://mirrors.aliyun.com/pypi/simple/ -d /root/nvdeps "$spec" \
    || echo "FAIL $spec"
done
ls /root/nvdeps | grep -iE 'cuda_bindings|cuda_pathfinder|markupsafe|mpmath'
# install everything from the local dir
python3 -m pip install --break-system-packages --no-warn-script-location \
  --no-index --find-links /root/nvdeps \
  /root/torch-2.10.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl 2>&1 | tail -3
python3 - <<'EOF'
import torch
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    x = torch.randn(2048, 2048, device='cuda')
    import time
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(50):
        x = x @ x
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f'GPU matmul: {dt:.2f}s ({50*2*2048**3/dt/1e12:.1f} TFLOPS)')
EOF
echo INSTALL_FINAL_RC=$?
