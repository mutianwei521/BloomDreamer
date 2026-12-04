#!/usr/bin/env bash
set -x
python3 -m pip install --break-system-packages --no-warn-script-location \
  --no-cache-dir "torch==2.10.0+cu128" \
  --index-url https://mirrors.aliyun.com/pypi/simple/ \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/ 2>&1 | tail -3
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
    print(f'GPU matmul 50x2048^3: {dt:.2f}s ({50*2*2048**3/dt/1e12:.1f} TFLOPS)')
else:
    raise SystemExit('CUDA NOT AVAILABLE')
EOF
echo TORCH2_RC=$?
