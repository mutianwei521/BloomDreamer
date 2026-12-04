#!/usr/bin/env bash
exec > /root/install_clean.log 2>&1
set -x
rm -rf /usr/local/lib/python3.12/dist-packages/torch \
       /usr/local/lib/python3.12/dist-packages/torch-*.dist-info \
       /usr/local/lib/python3.12/dist-packages/functorch \
       /root/.cache/pip
cd /root/nvdeps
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
echo INSTALL_CLEAN_RC=$?
