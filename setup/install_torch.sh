#!/usr/bin/env bash
# Retry torch install from the Aliyun pytorch mirror + re-clone dreamerv2.
set -x
for i in 1 2 3; do
  python3 -m pip install --break-system-packages --no-warn-script-location \
    --no-cache-dir torch \
    --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128 2>&1 | tail -2
  python3 -c 'import torch' 2>/dev/null && break
  echo "torch install attempt $i failed, retrying"
  sleep 3
done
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
RC=$?
cd /root
for i in 1 2 3 4 5; do
  rm -rf dreamerv2
  git clone --depth 1 https://github.com/RajGhugare19/dreamerv2 2>&1 | tail -1
  [ -d dreamerv2/dreamerv2 ] && break
  sleep 2
done
ls dreamerv2/dreamerv2 2>/dev/null | head -3
echo TORCH_SETUP_RC=$RC
