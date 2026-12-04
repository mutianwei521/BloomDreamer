#!/usr/bin/env bash
exec > /root/train_run3.log 2>&1
set -x
cd /root
pip() { python3 -m pip "$@"; }
pip install --break-system-packages --no-warn-script-location --no-deps \
  torch-2.10.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl 2>&1 | tail -2
for dep in typing-extensions sympy networkx jinja2 fsspec filelock; do
  python3 -c "import ${dep//-/_}" 2>/dev/null || \
    pip install --break-system-packages --no-warn-script-location \
      --index-url https://mirrors.aliyun.com/pypi/simple/ "$dep" 2>&1 | tail -1
done
python3 - <<'EOF'
import torch
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA NOT AVAILABLE'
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
echo "GPU_CHECK_RC=$?"
mkdir -p /root/dual_rssm_data
cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/train_dual_rssm.py /root/dual_rssm_data/
cd /root/dual_rssm_data
timeout 900 python3 train_dual_rssm.py --data dataset.npz \
  --epochs 150 --seq-len 32 --batch 16 --device cuda
echo "TRAIN_RC=$?"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv 2>/dev/null | head -2
echo TRAINING3_DONE
